from .coco import COCO_17, CocoKeypoint
from .coco_wholebody import COCO_WHOLEBODY_133, WholeBodyKeypoint
from .face import FACE_68, FaceKeypoint
from .halpe import HALPE_26, HalpeKeypoint
from .hand import HAND_21, HandKeypoint
from .human36m import HUMAN36M_17, Human36mKeypoint
from .mpii import MPII_16, MpiiKeypoint
from .openpose_body25 import OPENPOSE_BODY_25, Body25Keypoint

__all__ = [
    "COCO_17",
    "COCO_WHOLEBODY_133",
    "FACE_68",
    "HALPE_26",
    "HAND_21",
    "HUMAN36M_17",
    "MPII_16",
    "OPENPOSE_BODY_25",
    "Body25Keypoint",
    "CocoKeypoint",
    "FaceKeypoint",
    "HalpeKeypoint",
    "HandKeypoint",
    "Human36mKeypoint",
    "MpiiKeypoint",
    "WholeBodyKeypoint",
]
