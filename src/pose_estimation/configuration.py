from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from license_kit import UsePolicy
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

from .models.bottom_up import BottomUpSettings
from .models.lifting import LifterSettings
from .models.top_down import TopDownSettings
from .reconstruction import SpatialPoseReconstructor

if TYPE_CHECKING:
    from .visualization import PoseVisualizer, PoseVisualizerConfig, SpatialPoseVisualizer


@dataclass(frozen=True, kw_only=True)
class PoseConfig:
    """
    Everything an application configures for pose estimation, read from one Hydra or YAML file.

    Each has its own section; the downloader carries the Hub access and the intended use of the weights.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections), as the presets under ``config/<group>/`` show, so a Hydra config chooses presets in its defaults list
    and overrides any field from the command line, e.g. ``top_down.parameters.simcc_score_rule=mean`` or
    ``top_down.execution.onnx_runtime.accelerator=tensorrt``. ``from_config`` builds each present section with
    ``DictConfigHandler``; at least one estimator section is required. Every estimator loads its weights with the one
    ``model_downloader``, e.g. ``TopDownLoader.load(config.top_down, config.model_downloader)``.

    Attributes
    ----------
    top_down : TopDownSettings | None
        ViTPose, RTMPose or RTMW3D estimator of persons in given boxes; None if the config has none.
    bottom_up : BottomUpSettings | None
        RTMO estimator of every person in whole images; None if the config has none.
    lifter : LifterSettings | None
        MotionBERT lifter of 2D tracks to 3D; None if the config has none.
    model_downloader : ModelDownloader
        Downloader of every estimator's weights: its ``hub_settings`` (token source, endpoint, cache directory and
        offline mode, never a token) and the use policy checked against the licensing of the weights before anything
        is downloaded.
    visualizer : PoseVisualizerConfig | None
        Style and drawing backend of ``build_visualizer``; None if the config draws nothing. Needs the
        ``visualization`` extra.
    reconstructor : SpatialPoseReconstructor
        Turns the poses of a top-down estimator with depths, such as RTMW3D, into 3D poses.
    spatial_visualizer : SpatialPoseVisualizer | None
        Visualizer of 3D poses; None if the config draws none. Needs the ``visualization`` extra.

    Raises
    ------
    ValueError
        If no estimator section is given.
    """

    top_down: TopDownSettings | None = None
    bottom_up: BottomUpSettings | None = None
    lifter: LifterSettings | None = None
    model_downloader: ModelDownloader = field(default_factory=ModelDownloader)
    visualizer: "PoseVisualizerConfig | None" = None
    reconstructor: SpatialPoseReconstructor = field(default_factory=SpatialPoseReconstructor)
    spatial_visualizer: "SpatialPoseVisualizer | None" = None

    def __post_init__(self) -> None:
        if self.top_down is None and self.bottom_up is None and self.lifter is None:
            raise ValueError("A pose configuration needs a top-down, bottom-up or lifter section.")

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        *,
        top_down_key: str = "top_down",
        bottom_up_key: str = "bottom_up",
        lifter_key: str = "lifter",
        model_downloader_key: str = "model_downloader",
        use_policy_key: str = "use_policy",
        visualizer_key: str = "visualizer",
        reconstructor_key: str = "reconstructor",
        spatial_visualizer_key: str = "spatial_visualizer",
    ) -> "PoseConfig":
        """
        Build the configuration from the sections of a config, e.g. the one Hydra composed.

        Parameters
        ----------
        cfg : DictConfig
            Config holding the sections, such as the ``cfg`` of a ``@hydra.main`` function.
        top_down_key : str
            Dot-separated key of the ``TopDownSettings`` section; absent or ``null`` builds no top-down estimator.
        bottom_up_key : str
            Key of the ``BottomUpSettings`` section; absent or ``null`` builds no bottom-up estimator.
        lifter_key : str
            Key of the ``LifterSettings`` section; absent or ``null`` builds no lifter.
        model_downloader_key : str
            Key of the ``ModelDownloader`` section, holding ``hub_settings``; absent or ``null`` takes the defaults.
        use_policy_key : str
            Key of the ``license_kit.UsePolicy`` section, the downloader's use policy; absent or ``null`` checks no
            use.
        visualizer_key : str
            Key of the ``PoseVisualizerConfig`` section; absent or ``null`` draws nothing, ``{}`` takes the defaults.
        reconstructor_key : str
            Key of the ``SpatialPoseReconstructor`` section; absent or ``null`` takes the defaults.
        spatial_visualizer_key : str
            Key of the ``SpatialPoseVisualizer`` section; absent or ``null`` draws no 3D poses, ``{}`` takes the
            defaults.

        Returns
        -------
        PoseConfig
            The configuration.

        Raises
        ------
        TypeError
            If a section is not a mapping, or a field has a value of another type.
        ValueError
            If no estimator section is present, or a section has an unknown or missing field or an invalid value.
        """
        handler: DictConfigHandler = DictConfigHandler(cfg=cfg)
        model_downloader: ModelDownloader = handler.build_dataclass(
            ModelDownloader, key=model_downloader_key, is_empty_allowed=True
        )
        if cls._is_present(cfg, use_policy_key):
            # A dataclass builder does not build an optional nested section, so the policy has a section of its own.
            model_downloader = replace(
                model_downloader, use_policy=handler.build_dataclass(UsePolicy, key=use_policy_key)
            )
        return cls(
            top_down=handler.build_dataclass(TopDownSettings, key=top_down_key)
            if cls._is_present(cfg, top_down_key)
            else None,
            bottom_up=handler.build_dataclass(BottomUpSettings, key=bottom_up_key)
            if cls._is_present(cfg, bottom_up_key)
            else None,
            lifter=handler.build_dataclass(LifterSettings, key=lifter_key)
            if cls._is_present(cfg, lifter_key)
            else None,
            model_downloader=model_downloader,
            visualizer=cls._build_visualizer(handler, visualizer_key) if cls._is_present(cfg, visualizer_key) else None,
            reconstructor=handler.build_dataclass(
                SpatialPoseReconstructor, key=reconstructor_key, is_empty_allowed=True
            ),
            spatial_visualizer=cls._build_spatial_visualizer(handler, spatial_visualizer_key)
            if cls._is_present(cfg, spatial_visualizer_key)
            else None,
        )

    def build_visualizer(self) -> "PoseVisualizer":
        """
        Build the visualizer of the ``visualizer`` section.

        Returns
        -------
        PoseVisualizer
            Visualizer drawing poses in the configured style.

        Raises
        ------
        ValueError
            If the configuration has no visualizer section.
        """
        if self.visualizer is None:
            raise ValueError("The configuration has no visualizer section.")
        return self.visualizer.build()

    @staticmethod
    def _build_visualizer(handler: DictConfigHandler, key: str) -> "PoseVisualizerConfig":
        # Imported only when drawing is configured: estimation alone does not need the visualization extra.
        from .visualization import PoseVisualizerConfig

        return handler.build_dataclass(PoseVisualizerConfig, key=key, is_empty_allowed=True)

    @staticmethod
    def _build_spatial_visualizer(handler: DictConfigHandler, key: str) -> "SpatialPoseVisualizer":
        from .visualization import SpatialPoseVisualizer

        return handler.build_dataclass(SpatialPoseVisualizer, key=key, is_empty_allowed=True)

    @staticmethod
    def _is_present(cfg: DictConfig, key: str) -> bool:
        # Sections without defaults are optional: an absent or null section means that the component is not wanted.
        return OmegaConf.select(cfg, key) is not None
