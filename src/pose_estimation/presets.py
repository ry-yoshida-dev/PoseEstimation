from .models.bottom_up.method import BottomUpMethod
from .models.bottom_up.settings import BottomUpSettings
from .models.lifting.method import LifterMethod
from .models.lifting.settings import LifterSettings
from .models.top_down.method import TopDownMethod
from .models.top_down.settings import TopDownSettings
from .preset_catalog import PresetCatalog

TOP_DOWN_PRESETS: PresetCatalog[TopDownSettings, TopDownMethod] = PresetCatalog(TopDownSettings, "top_down", "top_down")
"""Presets of ViTPose, RTMPose, RTMW and DWPose, in ``config/top_down/<method>/`` under the ``top_down`` key."""

BOTTOM_UP_PRESETS: PresetCatalog[BottomUpSettings, BottomUpMethod] = PresetCatalog(
    BottomUpSettings, "bottom_up", "bottom_up"
)
"""Presets of RTMO, in ``config/bottom_up/rtmo/`` under the ``bottom_up`` key."""

LIFTER_PRESETS: PresetCatalog[LifterSettings, LifterMethod] = PresetCatalog(LifterSettings, "lifter", "lifting")
"""Presets of MotionBERT, in ``config/lifting/motionbert/`` under the ``lifter`` key."""
