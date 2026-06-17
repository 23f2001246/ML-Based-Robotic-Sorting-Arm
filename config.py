"""
config.py — Configuration for randomised bowl + box positions.

Key changes vs original:
  • Bowl positions are no longer fixed constants — scene.py draws them
    randomly each episode within BOWL_SPAWN_* bounds.
  • RED_BOWL_POS / BLUE_BOWL_POS are kept as *defaults* for the coord
    predictor training (where no scene exists yet), but the live scene
    overrides them via Scene.randomise_bowls().
  • Coord-predictor model path added.
"""
import math

# ─── Simulation ───────────────────────────────────────────────────────────────
SIM_TIMESTEP   = 1.0 / 240.0
GRAVITY        = -9.81
REAL_TIME_SIM  = True

# ─── Table ────────────────────────────────────────────────────────────────────
TABLE_HEIGHT   = 0.0
TABLE_HALF_EXT = [0.5, 0.5, 0.025]

# ─── Arm (Kuka IIWA) ──────────────────────────────────────────────────────────
ARM_URDF       = "kuka_iiwa/model.urdf"
ARM_BASE_POS   = [0.0, 0.0, 0.0]
ARM_BASE_ORI   = [0, 0, 0, 1]
ACTIVE_JOINTS  = [0, 1, 2, 3, 4, 5, 6]
GRIPPER_JOINT  = 6
JOINT_LOWER = [-2.96, -2.09, -2.96, -2.09, -2.96, -2.09, -3.05]
JOINT_UPPER = [ 2.96,  2.09,  2.96,  2.09,  2.96,  2.09,  3.05]
JOINT_RANGE = [u - l for u, l in zip(JOINT_UPPER, JOINT_LOWER)]

# ─── Boxes ────────────────────────────────────────────────────────────────────
BOX_HALF_EXT   = [0.025, 0.025, 0.025]
BOX_MASS       = 0.05
N_RED_BOXES    = 3
N_BLUE_BOXES   = 3
BOX_SPAWN_RMIN = 0.28
BOX_SPAWN_RMAX = 0.50
BOX_SPAWN_AMIN = math.radians(-130)
BOX_SPAWN_AMAX = math.radians( 130)

# ─── Bowl randomisation bounds ────────────────────────────────────────────────
# Each episode Scene.randomise_bowls() picks positions from these ranges.
# Radial distance from arm base (metres)
BOWL_SPAWN_RMIN  = 0.35
BOWL_SPAWN_RMAX  = 0.50
# Red bowl: left quadrant  (+X, +Y side)
BOWL_RED_AMIN    = math.radians( 30)
BOWL_RED_AMAX    = math.radians( 80)
# Blue bowl: right quadrant (+X, -Y side)
BOWL_BLUE_AMIN   = math.radians(-80)
BOWL_BLUE_AMAX   = math.radians(-30)

# ─── Bowl defaults (used when no scene is active, e.g. data collection) ───────
BOWL_DIST      = 0.42
RED_BOWL_POS   = [ BOWL_DIST * math.cos(math.radians(55)),
                   BOWL_DIST * math.sin(math.radians(55)),
                   TABLE_HEIGHT + 0.001]
BLUE_BOWL_POS  = [ BOWL_DIST * math.cos(math.radians(-55)),
                   BOWL_DIST * math.sin(math.radians(-55)),
                   TABLE_HEIGHT + 0.001]

BOWL_RADIUS = 0.12
BOWL_HEIGHT = 0.12

# ─── Heights ──────────────────────────────────────────────────────────────────
SAFE_HEIGHT  = 0.40
GRASP_HEIGHT = TABLE_HEIGHT + BOX_HALF_EXT[2] - 0.005
DROP_HEIGHT  = 0.30

# ─── Motion ───────────────────────────────────────────────────────────────────
MAX_FORCE      = 500
STEPS_PER_MOVE = 250
SETTLE_STEPS   = 40
# Higher gains = stiffer, more damped joints = less wiggling
POS_GAIN       = 0.3
VEL_GAIN       = 1.0

# ─── Camera ───────────────────────────────────────────────────────────────────
IMG_WIDTH  = 640
IMG_HEIGHT = 480
CAM_TARGET   = [0.0, 0.0, 0.0]
CAM_DISTANCE = 1.6
CAM_PITCH    = -90
CAM_YAW      = 0
CAM_ROLL     = 0
CAM_FOV      = 40
CAM_NEAR     = 0.01
CAM_FAR      = 3.0

# ─── Colours ──────────────────────────────────────────────────────────────────
RED_RGBA       = [0.9, 0.05, 0.05, 1.0]
BLUE_RGBA      = [0.05, 0.10, 0.90, 1.0]
TABLE_RGBA     = [0.76, 0.60, 0.42, 1.0]
RED_BOWL_RGBA  = [0.9, 0.1, 0.1, 0.8]
BLUE_BOWL_RGBA = [0.1, 0.1, 0.9, 0.8]

# ─── HSV thresholds ───────────────────────────────────────────────────────────
RED_HSV_RANGES = (
    ((0, 80, 40),   (15, 255, 255)),
    ((165, 80, 40), (180, 255, 255))
)
BLUE_HSV_RANGE = ([95, 80, 40], [135, 255, 255])
MIN_OBJECT_AREA = 80

# ─── Classifier ───────────────────────────────────────────────────────────────
CLASSIFIER_PATH  = "colour_classifier.pkl"
HSV_BINS         = 16

# ─── Coord predictor ──────────────────────────────────────────────────────────
COORD_MODEL_PATH = "coord_predictor.pkl"