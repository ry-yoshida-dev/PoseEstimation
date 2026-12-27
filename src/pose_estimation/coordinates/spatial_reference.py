from __future__ import annotations

from enum import Enum


class SpatialReference(Enum):
    """
    What the origin of the lifter's 3D poses is attached to: the camera, the world or each person's root joint.

    Attributes
    ----------
    CAMERA : str
        The camera center; axes follow the camera, so depth is the distance along the optical axis.
    WORLD : str
        A fixed scene frame shared by every camera and frame, such as a motion-capture or calibration frame.
    ROOT_RELATIVE : str
        A root joint of each pose, usually the pelvis, so poses carry shape and orientation but not position;
        3D lifters such as VideoPose3D and MotionBERT predict this.
    """

    CAMERA = "camera"
    WORLD = "world"
    ROOT_RELATIVE = "root_relative"
