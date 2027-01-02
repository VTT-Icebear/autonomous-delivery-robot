"""Configuration constants for the autonomous delivery robot simulation.

Rule from the assignment:
- All simulation physics, geometry, and control live strictly in METRES and SECONDS.
- Pixel conversion constants (SCALE, HUD_HEIGHT, etc.) are ONLY used by renderer.py.
"""

# ---------------------------------------------------------------------------
# 1. World & Grid Geometry (metres)
# ---------------------------------------------------------------------------
WORLD_W: float = 10.0          # Building width  (m), along +X
WORLD_H: float = 8.0           # Building height (m), along +Y
CELL_SIZE: float = 0.5         # Width/height of one grid cell (m)

GRID_COLS: int = int(round(WORLD_W / CELL_SIZE))   # 20 columns
GRID_ROWS: int = int(round(WORLD_H / CELL_SIZE))   # 16 rows

# Start S and Goal G cells in (col, row) coordinates
START_CELL: tuple[int, int] = (1, 1)
GOAL_CELL: tuple[int, int] = (18, 14)
START_THETA: float = 0.0       # Initial heading in radians (0 = facing +X)

# Random obstacles placed from a seed (excluding walls & safe zones around S/G)
DEFAULT_SEED: int = 42
NUM_OBSTACLES: int = 22

# ---------------------------------------------------------------------------
# 2. Simulation Timing (seconds)
# ---------------------------------------------------------------------------
DT: float = 0.02               # Fixed simulation step: 0.02 s (50 Hz)
FPS: int = int(round(1.0 / DT))

# ---------------------------------------------------------------------------
# 3. Robot Geometry & Kinematics Limits (R1 — metres, m/s, rad/s)
# ---------------------------------------------------------------------------
WHEELBASE_L: float = 0.30      # Distance between left and right wheels (m)
ROBOT_RADIUS: float = 0.16     # Circular robot body radius (m), fits in 0.5 m cell
V_MAX: float = 1.20            # Maximum linear speed of each wheel (m/s)

# Go-to-point controller gains
V_CRUISE: float = 1.00         # Desired cruising linear speed (m/s)
OMEGA_MAX: float = 3.20        # Maximum commanded turn rate (rad/s, ~183 deg/s)
K_V: float = 2.0               # Proportional gain for linear speed
K_OMEGA: float = 3.2           # Proportional gain for angular rate
ROTATE_THRESHOLD: float = 0.35 # rad (~20 deg): rotate in place if |angle_err| > this
WAYPOINT_TOLERANCE: float = 0.10  # metres: advance to next intermediate A* waypoint
REPLAN_CENTER_RADIUS: float = 0.14  # metres: skip the first cell centre when already close
GOAL_TOLERANCE: float = 0.12      # metres: evaluation radius around the centre of G
STOP_RADIUS: float = 0.06         # stop on the estimate, leaving room for odometry error
OFF_PATH_REPLAN_DIST: float = 0.85  # metres: trigger replan if robot drifts far off path

# Manual keyboard test speeds (for testing R1 interactively)
MANUAL_V: float = 0.70         # m/s
MANUAL_OMEGA: float = 2.40     # rad/s

# ---------------------------------------------------------------------------
# 3b. Wheel Encoder Noise Parameters (R2 — Odometry)
# ---------------------------------------------------------------------------
ENCODER_NOISE_STEP: float = 0.01     # Increment/decrement via +/- keys (1% steps)
ENCODER_NOISE_MAX: float = 0.25      # Max adjustable noise level
ENCODER_BIAS_RATIO: float = 0.01     # Tiny systematic right-wheel bias = ratio * alpha
                                     # (models slight wheel diameter mismatch; 0 when alpha=0)

# EKF model assumptions only. These do not change the simulated sensor data.
WHEEL_MODEL_STD: float = 0.01       # additional uncertainty per metre of wheel travel
WALL_RANGE_STD: float = 0.001       # assumed 1 mm standard deviation for a wall match
WALL_MATCH_MARGIN: float = 0.08     # geometric limit in metres, independent of mapping

# ---------------------------------------------------------------------------
# 3c. Range Sensor & Occupancy Grid Parameters (R3 — Sensing & Mapping)
# ---------------------------------------------------------------------------
CELL_UNKNOWN: int = -1
CELL_FREE: int = 0
CELL_OCCUPIED: int = 1

SENSOR_NUM_RAYS: int = 24            # Number of range rays around the robot
SENSOR_MAX_RANGE: float = 2.50       # Maximum sensor detection range (metres)
FACE_MARGIN: float = 0.04            # metres: cell-face tolerance for mapping
SENSOR_RAY_STEP: float = 0.04        # Ray-marching step size (metres, << CELL_SIZE)

# Local avoidance during A* driving. Distances are measured from the robot centre.
REPULSION_RANGE: float = ROBOT_RADIUS + 0.04
REPULSION_GAIN: float = 0.10
STOP_CLEARANCE: float = 0.01         # extra space beyond the body for a predicted step

# The same wheel-noise process is used with and without wall correction.
ENCODER_NOISE_DEFAULT: float = 0.01

# ---------------------------------------------------------------------------
# 4. Rendering Constants (pixels — ONLY used in renderer.py)
# ---------------------------------------------------------------------------
SCALE: int = 52                # Pixels per metre (10m x 8m -> 520 x 416 px per panel)
HEADER_HEIGHT: int = 50        # Top title/seed/status bar height (px)
PANEL_TITLE_H: int = 28        # Strip above the two side-by-side map panels (px)
RULER_LEFT: int = 42           # Left metre ruler & margin (px)
PANEL_GAP: int = 44            # Gap between True World and Robot Map (includes right ruler)
RIGHT_PAD: int = 20            # Right outer margin (px)
RULER_BOTTOM: int = 26         # Bottom metre ruler height (px)
DOCK_GAP: int = 8              # Gap between rulers and bottom telemetry dock (px)
DOCK_HEIGHT: int = 156         # Bottom 4-card telemetry dock height (px)
BOTTOM_PAD: int = 14           # Bottom outer margin (px)

MAP_W_PX: int = GRID_COLS * int(round(CELL_SIZE * SCALE))   # 520 px
MAP_H_PX: int = GRID_ROWS * int(round(CELL_SIZE * SCALE))   # 416 px

WINDOW_W: int = RULER_LEFT + MAP_W_PX + PANEL_GAP + MAP_W_PX + RIGHT_PAD
WINDOW_H: int = (
    HEADER_HEIGHT + PANEL_TITLE_H + MAP_H_PX + RULER_BOTTOM + DOCK_GAP + DOCK_HEIGHT + BOTTOM_PAD
)

# Modern Robotics Studio color palette (R, G, B)
COLOR_BG = (13, 17, 23)            # Deep slate outer canvas
COLOR_HEADER_BG = (17, 23, 32)     # Slightly elevated header bar
COLOR_CARD_BG = (22, 28, 39)       # Telemetry cards
COLOR_CARD_BORDER = (41, 52, 70)   # Crisp card borders
COLOR_KEYCAP_BG = (32, 41, 56)     # Styled keyboard hint pills
COLOR_KEYCAP_BORDER = (62, 76, 99)

# Architectural Map Canvas colors
COLOR_FLOOR = (246, 248, 251)
COLOR_GRID_MINOR = (226, 232, 240)
COLOR_GRID_MAJOR = (203, 213, 225)
COLOR_WALL_BASE = (30, 41, 59)
COLOR_WALL_TOP = (51, 65, 85)
COLOR_WALL_EDGE = (15, 23, 42)
COLOR_CRATE_BASE = (212, 108, 62)
COLOR_CRATE_INNER = (229, 132, 84)
COLOR_CRATE_TRIM = (156, 70, 36)

# Robot's Occupancy Grid colors (R3)
COLOR_MAP_UNKNOWN = (44, 54, 72)         # Unexplored fog-of-war slate
COLOR_MAP_UNKNOWN_GRID = (56, 68, 90)    # Faint grid inside unknown cells
COLOR_MAP_FREE = (241, 245, 249)         # Observed free space
COLOR_MAP_OBS_SEEN = (224, 88, 68)       # Newly discovered obstacle cell
COLOR_MAP_OBS_BORDER = (164, 50, 36)
COLOR_RAY_TRUE = (16, 185, 129)          # Sensor rays in True World
COLOR_RAY_EST = (56, 189, 248)           # Projected rays in Robot's Map
COLOR_RAY_HIT = (251, 146, 60)           # Ray hit point marker
COLOR_PATH = (168, 85, 247)              # A* planned path (vivid violet)
COLOR_PATH_NODE = (216, 180, 254)        # Waypoint dots along planned path
COLOR_ACTIVE_WP = (250, 204, 21)         # Current active waypoint highlight

COLOR_START_BG = (209, 250, 229)
COLOR_START_BORDER = (16, 185, 129)
COLOR_START_TEXT = (6, 95, 70)
COLOR_GOAL_BG = (219, 234, 254)
COLOR_GOAL_BORDER = (59, 130, 246)
COLOR_GOAL_TEXT = (30, 64, 175)

COLOR_ROBOT_TRUE = (16, 185, 129)
COLOR_ROBOT_HIGHLIGHT = (110, 231, 183)
COLOR_ROBOT_COLLIDE = (239, 68, 68)
COLOR_ROBOT_OUTLINE = (6, 78, 59)
COLOR_ROBOT_EST = (56, 189, 248)        # Sky-blue/cyan for estimated pose (R2)
COLOR_ROBOT_EST_OUTLINE = (14, 116, 144)
COLOR_DRIFT_LINE = (244, 114, 182)      # Pink/magenta connector between true & est pose
COLOR_WHEEL = (17, 24, 39)

COLOR_TARGET = (245, 158, 11)
COLOR_ACCENT_BLUE = (56, 189, 248)
COLOR_ACCENT_AMBER = (245, 158, 11)
COLOR_TEXT = (241, 245, 249)
COLOR_TEXT_SUB = (148, 163, 184)
COLOR_TEXT_MUTED = (100, 116, 139)
COLOR_WARN = (248, 113, 113)

