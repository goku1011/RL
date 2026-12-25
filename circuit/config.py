import numpy as np

# Screen settings
SCREEN_WIDTH = 1920*1.7
SCREEN_HEIGHT = 1080*1.7
FPS = 60

# World settings
WORLD_WIDTH = 1920*1.7
WORLD_HEIGHT = 1080*1.7

# Track settings
TRACK_CENTER = (
    WORLD_WIDTH // 2,
    WORLD_HEIGHT // 2
)
TRACK_WIDTH = 120
TRACK_RADIUS_X = 850
TRACK_RADIUS_Y = 550

# Car settings
CAR_LENGTH = 30
CAR_WIDTH = 16
WHEELBASE = 24

# Vehicle physics
MAX_SPEED = 400       # pixels per second
ACCELERATION = 300
BRAKING = 200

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