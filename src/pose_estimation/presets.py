from dictconfig_handler import PresetCatalog

from .models.bottom_up import BottomUpSettings
from .models.lifting import LifterSettings
from .models.top_down import TopDownSettings

TOP_DOWN_PRESETS: PresetCatalog[TopDownSettings] = PresetCatalog(
    TopDownSettings, package="pose_estimation", section="top_down", group="top_down"
)
"""Presets of ViTPose, RTMPose and RTMW3D, such as ``top_down/rtmpose/m_body7_256x192``."""

BOTTOM_UP_PRESETS: PresetCatalog[BottomUpSettings] = PresetCatalog(
    BottomUpSettings, package="pose_estimation", section="bottom_up", group="bottom_up"
)
"""Presets of RTMO, such as ``bottom_up/rtmo/m_body7_640x640``."""

LIFTER_PRESETS: PresetCatalog[LifterSettings] = PresetCatalog(
    LifterSettings, package="pose_estimation", section="lifter", group="lifting"
)
"""Presets of MotionBERT, such as ``lifting/motionbert/h36m``."""
