from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from hugging_face_account import Credential, HubConfig
from license_kit import LicenseExpression, UsePolicy, UsePolicyConfig
from omegaconf import DictConfig, OmegaConf

from .models.bottom_up.settings import BottomUpSettings
from .models.lifting.settings import LifterSettings
from .models.top_down.settings import TopDownSettings

if TYPE_CHECKING:
    from .models.bottom_up import BottomUpPoseEstimator
    from .models.lifting import PoseLifter
    from .models.top_down import TopDownPoseEstimator
    from .visualization import PoseVisualizer, PoseVisualizerConfig


@dataclass(frozen=True, kw_only=True)
class PoseConfig:
    """
    One configuration of pose estimation.

    Everything a configuration file states about pose estimation: the estimators, Hub access, the intended use and the
    drawing of results, each in its own section.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections); an estimator section names its ``method`` and that method's ``parameters``, as in the presets under
    ``config/<group>/<method>/``, so a Hydra config chooses presets in its defaults list and overrides any field from
    the command line, e.g. ``top_down.parameters.simcc_score_rule=mean`` or
    ``top_down.onnx_runtime.accelerator=tensorrt``. ``from_config`` builds each present section with
    ``DictConfigHandler``; at least one estimator section is required.

    Attributes
    ----------
    top_down : TopDownSettings | None
        ViTPose or RTMPose-family estimator of persons in given boxes; None if the config has none.
    bottom_up : BottomUpSettings | None
        RTMO estimator of every person in whole images; None if the config has none.
    lifter : LifterSettings | None
        MotionBERT lifter of 2D tracks to 3D; None if the config has none.
    hub : HubConfig
        Token source, endpoint, cache directory and offline mode of every download; never a token.
    use_policy : UsePolicyConfig | None
        Intended use checked against the licensing of the weights before anything is downloaded; None checks nothing.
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
    hub: HubConfig = field(default_factory=HubConfig)
    use_policy: UsePolicyConfig | None = None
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
        hub_key: str = "hub",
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
        hub_key : str
            Key of the ``HubConfig`` section; absent or ``null`` takes the defaults.
        use_policy_key : str
            Key of the ``UsePolicyConfig`` section; absent or ``null`` checks no use.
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
            hub=handler.build_dataclass(HubConfig, key=hub_key, is_empty_allowed=True),
            use_policy=handler.build_dataclass(UsePolicyConfig, key=use_policy_key)
            if cls._is_present(cfg, use_policy_key)
            else None,
            visualizer=visualizer,
        )

    def build_top_down(
        self, *, credential: Credential | None = None, licensing: LicenseExpression | None = None
    ) -> "TopDownPoseEstimator":
        """
        Load the top-down estimator, after checking the use policy, as ``TopDownSettings.build`` does.

        Parameters
        ----------
        credential : Credential | None
            Credential replacing the configured token source; None takes ``hub.credential``.
        licensing : LicenseExpression | None
            Licensing of local weights; None looks catalog weights up in ``PoseWeightsCatalog``.

        Returns
        -------
        TopDownPoseEstimator
            Loaded estimator.

        Raises
        ------
        ValueError
            If the configuration has no top-down section.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if self.top_down is None:
            raise ValueError("The configuration has no top-down section.")
        return self.top_down.build(
            hub_settings=self.hub.to_settings(credential), use_policy=self._policy(), licensing=licensing
        )

    def build_bottom_up(
        self, *, credential: Credential | None = None, licensing: LicenseExpression | None = None
    ) -> "BottomUpPoseEstimator":
        """
        Load the bottom-up estimator, after checking the use policy, as ``BottomUpSettings.build`` does.

        Parameters
        ----------
        credential : Credential | None
            Credential replacing the configured token source; None takes ``hub.credential``.
        licensing : LicenseExpression | None
            Licensing of local weights; None looks catalog weights up in ``PoseWeightsCatalog``.

        Returns
        -------
        BottomUpPoseEstimator
            Loaded estimator.

        Raises
        ------
        ValueError
            If the configuration has no bottom-up section.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if self.bottom_up is None:
            raise ValueError("The configuration has no bottom-up section.")
        return self.bottom_up.build(
            hub_settings=self.hub.to_settings(credential), use_policy=self._policy(), licensing=licensing
        )

    def build_lifter(
        self, *, credential: Credential | None = None, licensing: LicenseExpression | None = None
    ) -> "PoseLifter":
        """
        Load the lifter, after checking the use policy, as ``LifterSettings.build`` does.

        Parameters
        ----------
        credential : Credential | None
            Credential replacing the configured token source; None takes ``hub.credential``.
        licensing : LicenseExpression | None
            Licensing of local weights; None looks catalog weights up in ``PoseWeightsCatalog``.

        Returns
        -------
        PoseLifter
            Loaded lifter.

        Raises
        ------
        ValueError
            If the configuration has no lifter section.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if self.lifter is None:
            raise ValueError("The configuration has no lifter section.")
        return self.lifter.build(
            hub_settings=self.hub.to_settings(credential), use_policy=self._policy(), licensing=licensing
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

    def _policy(self) -> UsePolicy | None:
        return None if self.use_policy is None else self.use_policy.to_policy()

    @staticmethod
    def _is_present(cfg: DictConfig, key: str) -> bool:
        # Sections without defaults are optional: an absent or null section means that the component is not wanted.
        return OmegaConf.select(cfg, key) is not None
