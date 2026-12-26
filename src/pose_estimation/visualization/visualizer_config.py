from dataclasses import dataclass, field

from image_drawing.configs import DrawerConfig

from .style_config import PoseStyleConfig
from .visualizer import PoseVisualizer


@dataclass(frozen=True, kw_only=True)
class PoseVisualizerConfig:
    """
    ``PoseVisualizer`` in the shape of a configuration file section, built by any dataclass builder.

    Attributes
    ----------
    style : PoseStyleConfig
        Appearance of the poses; by default ``PoseStyle()``.
    drawer : image_drawing.configs.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    style: PoseStyleConfig = field(default_factory=PoseStyleConfig)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def build(self) -> PoseVisualizer:
        """
        Build the visualizer of this configuration.

        Returns
        -------
        PoseVisualizer
            Visualizer with the style and drawer of the configuration.
        """
        return PoseVisualizer(style=self.style.to_style(), backend=self.drawer.build())
