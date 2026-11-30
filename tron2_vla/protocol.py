"""Wire contract for the TRON2 15 Hz pi0.5 checkpoint."""

VERSION = 2
MODEL = "tron2_pi05_full_seed42_2999"
FPS = 15
HORIZON = 50
MAX_BODY = 4_000_000
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
PROMPT = "pick up the doll and place it into the box"
ARM_JOINTS = tuple(
    f"{joint}_{side}_Joint"
    for side in ("L", "R")
    for joint in ("abad", "hip", "yaw", "knee", "wrist_yaw", "wrist_pitch", "wrist_roll")
)
HEAD_JOINTS = ("head_pitch_Joint", "head_yaw_Joint")
STATE_ORDER = (*ARM_JOINTS, "left_gripper", "right_gripper")
DIMENSIONS = len(STATE_ORDER)
