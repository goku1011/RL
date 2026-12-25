import numpy as np

# Screen settings
SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 1100
FPS = 60

# Track settings
TRACK_CENTER = (800, 550)
TRACK_RADIUS_X = 500
TRACK_RADIUS_Y = 300
TRACK_WIDTH = 100

# Car settings
CAR_LENGTH = 30
CAR_WIDTH = 16
WHEELBASE = 24

# Vehicle physics
MAX_SPEED = 350       # pixels per second
ACCELERATION = 180
BRAKING = 300

MAX_STEERING_ANGLE = 0.55  # radians
STEERING_SPEED = 2.5       # radians per second

ACTION_LOW = np.array(
    [-1.0, 0.0, 0.0],
    dtype=np.float32
)

ACTION_HIGH = np.array(
    [1.0, 1.0, 1.0],
    dtype=np.float32
)