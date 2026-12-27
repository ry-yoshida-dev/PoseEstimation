from dataclasses import dataclass, field

from image_drawing import DrawerConfig

from .style import PoseStyle
from .visualizer import PoseVisualizer


@dataclass(frozen=True, kw_only=True)
class PoseVisualizerConfig:
    """
    ``PoseVisualizer`` as a section of a YAML or Hydra configuration.

    Attributes
    ----------
    style : PoseStyle
        Appearance of the poses; by default ``PoseStyle()``.
    drawer : image_drawing.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    style: PoseStyle = field(default_factory=PoseStyle)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def build(self) -> PoseVisualizer:
        """
        Build the visualizer of this configuration.

        Returns
        -------
        PoseVisualizer
            Visualizer with the style and drawer of the configuration.
        """
        return PoseVisualizer(style=self.style, backend=self.drawer.build())
