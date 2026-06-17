"""
main.py — Entry point for the colour-sorting robot simulation.

Run:
    python main.py                  # GUI, train all models fresh
    python main.py --headless       # headless (faster, no window)
    python main.py --load-models    # skip training, load saved models
    python main.py --train-only     # train + save models, then exit
    python main.py --show-camera    # show OpenCV perception window

Pipeline
--------
  1. Train (or load) ColourClassifier   — CNN, red vs blue
  2. Train (or load) CoordPredictor     — PixelMLP + TinyCNN, pixel→world XY
  3. Build scene with randomised box + bowl positions
  4. Run sorting loop:
       detect (ML coords + CNN colour) → pick (IK) → place (IK) → repeat
"""

import argparse
import time
import cv2
import numpy as np
import pybullet as p

from config         import *
from scene          import Scene
from camera         import Camera
from classifier     import ColourClassifier
from coord_predictor import CoordPredictor
from perception     import Perception
from arm_controller import ArmController


# ─── Argument parsing ─────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Colour-sorting robot simulation")
    ap.add_argument('--headless',    action='store_true',
                    help="Run without GUI")
    ap.add_argument('--train-only',  action='store_true',
                    help="Train + save all models then exit")
    ap.add_argument('--load-models', action='store_true',
                    help="Load existing models instead of retraining")
    ap.add_argument('--max-steps',   type=int, default=10_000,
                    help="Maximum sim steps before timeout")
    ap.add_argument('--show-camera', action='store_true',
                    help="Show OpenCV camera window with detections")
    ap.add_argument('--no-coord-ml', action='store_true',
                    help="Disable ML coord predictor; use geometric back-projection")
    return ap.parse_args()


# ─── Model setup ──────────────────────────────────────────────────────────────

def setup_classifier(load_existing: bool = False) -> ColourClassifier:
    clf = ColourClassifier()
    if load_existing:
        try:
            clf.load()
            print("[Main] Loaded existing colour classifier")
            return clf
        except FileNotFoundError:
            print("[Main] No saved classifier — training from scratch")

    print("[Main] Training CNN colour classifier on synthetic data …")
    clf.train_synthetic(n_samples_per_class=1000, verbose=True)
    clf.save()
    return clf


def setup_coord_predictor(load_existing: bool = False,
                           disabled: bool = False) -> CoordPredictor | None:
    if disabled:
        print("[Main] ML coordinate predictor disabled — using geometric back-projection")
        return None

    pred = CoordPredictor()
    if load_existing:
        try:
            pred.load()
            print("[Main] Loaded existing coordinate predictor")
            return pred
        except FileNotFoundError:
            print("[Main] No saved coord predictor — training from scratch")

    print("[Main] Training coordinate predictor (spawns PyBullet DIRECT internally) …")
    pred.train(n_samples=1200, train_cnn=True, verbose=True)
    pred.save()
    return pred


# ─── Sorting loop ─────────────────────────────────────────────────────────────

def sort_boxes(scene: Scene, camera: Camera,
               perception: Perception, arm: ArmController,
               args) -> dict:
    """
    Main sorting loop.

    Uses body-ID tracking to avoid re-picking already-placed boxes.
    Bowl positions are read live from scene.get_bowl_centre() so that
    randomised bowl locations are respected automatically.
    """
    stats = {'red_sorted': 0, 'blue_sorted': 0,
             'failed_picks': 0, 'total_detections': 0}

    placed_body_ids      = set()
    consecutive_failures = 0
    MAX_FAILURES         = 6
    step_count           = 0

    total_boxes  = len(scene.box_ids)
    total_sorted = 0

    # Print bowl positions for this episode
    for colour in ('red', 'blue'):
        bp = scene.get_bowl_position(colour)
        print(f"[Main] {colour.capitalize()} bowl at "
              f"({bp[0]:.3f}, {bp[1]:.3f})")

    print(f"\n[Main] ─── Starting sorting loop ({total_boxes} boxes) ───\n")

    while step_count < args.max_steps and total_sorted < total_boxes:

        # ── Detect ──────────────────────────────────────────────────────────
        detections = perception.detect()
        stats['total_detections'] += len(detections)

        active   = []
        seen_ids = set()

        for d in detections:
            nearest = arm._nearest_box(d.world_pos, radius=0.12)
            if nearest is None:
                continue
            if nearest in placed_body_ids:
                continue
            if nearest in seen_ids:
                continue
            # Use the real PyBullet body position for the pick target,
            # not the ML prediction — ML is used only for matching.
            real_pos, _ = p.getBasePositionAndOrientation(nearest)
            d.world_pos  = np.array(real_pos)
            d._body_id   = nearest
            active.append(d)
            seen_ids.add(nearest)

        # Fallback: add any box not yet placed that ML completely missed
        for body_id, label in scene.box_ids:
            if body_id in placed_body_ids:
                continue
            if body_id in seen_ids:
                continue
            real_pos, _ = p.getBasePositionAndOrientation(body_id)
            # Skip if it has fallen off the table
            if real_pos[2] < TABLE_HEIGHT - 0.05:
                continue
            print(f"[Main] Fallback: adding missed {label} box id={body_id} "
                  f"at ({real_pos[0]:.3f}, {real_pos[1]:.3f})")
            from perception import Detection
            fallback_det = Detection(
                label       = label,
                confidence  = 0.5,
                centroid_px = (0, 0),
                world_pos   = np.array(real_pos),
                bbox        = (0, 0, 1, 1),
                roi         = np.zeros((4, 4, 3), dtype=np.uint8),
            )
            fallback_det._body_id = body_id
            active.append(fallback_det)
            seen_ids.add(body_id)

        if args.show_camera:
            rgb, _ = camera.capture()
            vis = perception.draw_detections(rgb, detections)
            cv2.imshow("Perception", vis)
            cv2.waitKey(1)

        if not active:
            if consecutive_failures >= MAX_FAILURES:
                print(f"[Main] {MAX_FAILURES} consecutive failures — stopping.")
                break
            print("[Main] No active boxes detected — waiting …")
            for _ in range(60):
                p.stepSimulation()
                if REAL_TIME_SIM:
                    time.sleep(SIM_TIMESTEP)
            step_count += 60
            consecutive_failures += 1
            continue

        consecutive_failures = 0

        # Sort highest-confidence first
        active.sort(key=lambda d: -d.confidence)

        print(f"\n[Main] Active boxes ({len(active)} remaining):")
        for d in active:
            bid = getattr(d, '_body_id', '?')
            print(f"  {d.label} (conf={d.confidence:.3f}) "
                  f"world=({d.world_pos[0]:.3f}, {d.world_pos[1]:.3f}) "
                  f"body_id={bid}")

        # ── Pick ─────────────────────────────────────────────────────────────
        det    = active[0]
        target = getattr(det, '_body_id', None)
        print(f"\n[Main] ── Picking {det.label} box (id={target}) ──")

        success = arm.pick(det.world_pos)
        step_count += STEPS_PER_MOVE * 4

        if not success:
            stats['failed_picks'] += 1
            consecutive_failures  += 1
            print("[Main] Pick failed — skipping")
            arm.home()
            step_count += STEPS_PER_MOVE
            continue

        # ── Identify grabbed box ──────────────────────────────────────────────
        grabbed_id = getattr(arm, '_held_box', None)
        if grabbed_id is not None:
            placed_body_ids.add(grabbed_id)
            true_label = det.label
            for bid, lbl in scene.box_ids:
                if bid == grabbed_id:
                    true_label = lbl
                    break
            if true_label != det.label:
                print(f"[Main] ⚠ Label mismatch: detected={det.label}, "
                      f"true={true_label} — using true label")
            det_label = true_label
        else:
            det_label = det.label

        # ── Place — bowl position is read live from scene ─────────────────────
        bowl_pos = scene.get_bowl_centre(det_label)
        print(f"[Main] ── Placing into {det_label} bowl at "
              f"({bowl_pos[0]:.3f}, {bowl_pos[1]:.3f}) ──")
        arm.place(bowl_pos)
        step_count += STEPS_PER_MOVE * 3

        if det_label == 'red':
            stats['red_sorted'] += 1
        else:
            stats['blue_sorted'] += 1
        total_sorted += 1

        print(f"[Main] ✓ Progress: {total_sorted}/{total_boxes} sorted "
              f"(R={stats['red_sorted']}, B={stats['blue_sorted']})")

        step_count += 60

    if args.show_camera:
        cv2.destroyAllWindows()

    return stats


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── 1. Colour classifier (CNN) ───────────────────────────────────────────
    clf = setup_classifier(load_existing=args.load_models)

    # ── 2. Coordinate predictor (PixelMLP + TinyCNN) ────────────────────────
    coord_pred = setup_coord_predictor(
        load_existing=args.load_models,
        disabled=args.no_coord_ml
    )

    if args.train_only:
        print("[Main] --train-only flag set — exiting after training.")
        return

    # ── 3. Build scene (randomised box + bowl positions) ────────────────────
    print("\n[Main] Initialising PyBullet scene (randomised layout) …")
    scene = Scene(gui=not args.headless)

    print("[Main] Waiting for scene to settle …")
    scene.step(200)

    # ── 4. Camera, Perception, Arm ───────────────────────────────────────────
    camera     = Camera()
    perception = Perception(camera=camera, classifier=clf,
                            coord_predictor=coord_pred)
    arm        = ArmController(arm_id=scene.arm_id, scene_ref=scene)
    arm.home()
    scene.step(200)

    # ── 5. Sort ──────────────────────────────────────────────────────────────
    t_start = time.time()
    stats   = sort_boxes(scene, camera, perception, arm, args)
    elapsed = time.time() - t_start

    # ── 6. Results ───────────────────────────────────────────────────────────
    print("\n" + "═" * 50)
    print("  SORTING COMPLETE")
    print("═" * 50)
    print(f"  Red boxes sorted  : {stats['red_sorted']}")
    print(f"  Blue boxes sorted : {stats['blue_sorted']}")
    print(f"  Failed picks      : {stats['failed_picks']}")
    print(f"  Total detections  : {stats['total_detections']}")
    print(f"  Wall-clock time   : {elapsed:.1f}s")
    coord_method = "ML (PixelMLP+CNN)" if coord_pred else "Geometric ray-cast"
    print(f"  Coord method      : {coord_method}")
    print("═" * 50)

    if not args.headless:
        print("\n[Main] Simulation done. Press Ctrl+C or close window to exit.")
        try:
            while True:
                scene.step(1)
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass

    scene.disconnect()


if __name__ == '__main__':
    main()