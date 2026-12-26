from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from license_kit import UsePolicy
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

from .models.bottom_up.settings import BottomUpSettings
from .models.lifting.settings import LifterSettings
from .models.top_down.settings import TopDownSettings

if TYPE_CHECKING:
    from .visualization import PoseVisualizer, PoseVisualizerConfig


@dataclass(frozen=True, kw_only=True)
class PoseConfig:
    """
    One configuration of pose estimation.

    Everything a configuration file states about pose estimation: the estimators, the downloader of their weights
    with its Hub access and intended use, and the drawing of results, each in its own section.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections); an estimator section names its ``method`` and that method's ``parameters``, as in the presets under
    ``config/<group>/<method>/``, so a Hydra config chooses presets in its defaults list and overrides any field from
    the command line, e.g. ``top_down.parameters.simcc_score_rule=mean`` or
    ``top_down.onnx_runtime.accelerator=tensorrt``. ``from_config`` builds each present section with
    ``DictConfigHandler``; at least one estimator section is required. Every estimator loads its weights with the one
    ``model_downloader``, e.g. ``config.top_down.build(config.model_downloader)``.

    Attributes
    ----------
    top_down : TopDownSettings | None
        ViTPose or RTMPose-family estimator of persons in given boxes; None if the config has none.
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
        visualizer: PoseVisualizerConfig | None = None
        if cls._is_present(cfg, visualizer_key):
            # Imported only when drawing is configured: estimation alone does not need the visualization extra.
            from .visualization import visualizer_config

            visualizer = handler.build_dataclass(
                visualizer_config.PoseVisualizerConfig, key=visualizer_key, is_empty_allowed=True
            )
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
            visualizer=visualizer,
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
    def _is_present(cfg: DictConfig, key: str) -> bool:
        # Sections without defaults are optional: an absent or null section means that the component is not wanted.
        return OmegaConf.select(cfg, key) is not None
