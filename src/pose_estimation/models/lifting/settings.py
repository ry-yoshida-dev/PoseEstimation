from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer
from hugging_face_account import HubSettings
from inference_engine import RuntimeSettings
from license_kit import LicenseExpression, UsePolicy
from model_downloader import ModelDownloader

from ...runtime import LoadedGraph, MethodSettingsKey, ModelRuntime
from ...weights import DownloaderChoice, ResolvedWeights
from .method import LifterMethod
from .parameter import LifterParameters

if TYPE_CHECKING:
    from inference_engine import GraphRuntime

    from .lifter import PoseLifter


@dataclass(frozen=True, kw_only=True, eq=False)
class LifterSettings(RuntimeSettings):
    """
    Everything needed to load and run a 3D pose lifter: the ``lifter`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``MotionBertParameters``), built by ``DataclassInitializer`` and validated on construction; missing fields take
    their defaults, and two settings are equal when they build equal parameters and agree on every other field. The
    runtime fields are those of InferenceEngine's ``RuntimeSettings``; MotionBERT runs with ``pytorch``. The presets
    under ``config/lifting/<method>/`` write every field.

    Attributes
    ----------
    method : LifterMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass.
    weights : str
        Name of ``PoseWeightsCatalog`` weights, or path of a local checkpoint.
    max_batch_size : int
        Most clips per model call, mirrored ones included.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``weights`` is blank, ``max_batch_size`` is too small, the method does not run
        with ``runtime``, or a field of ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: LifterMethod = LifterMethod.MOTIONBERT
    parameters: dict[str, object | None] = field(default_factory=dict)
    weights: str
    max_batch_size: int = 32

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        parameters: LifterParameters = self.build_parameters()
        parameters.check_batch_size(self.max_batch_size)
        ModelRuntime.check(self, parameters.runtimes, None, self.method.value)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LifterSettings):
            return NotImplemented
        return MethodSettingsKey.of(self, self.build_parameters()) == MethodSettingsKey.of(
            other, other.build_parameters()
        )

    def build_parameters(self) -> LifterParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        LifterParameters
            The method's parameter dataclass, with defaults for the fields ``parameters`` omits.
        """
        return DataclassInitializer.build(self.method.parameters_type, self.parameters)

    def build(
        self,
        *,
        hub_settings: HubSettings | None = None,
        use_policy: UsePolicy | None = None,
        model_downloader: ModelDownloader | None = None,
        licensing: LicenseExpression | None = None,
    ) -> "PoseLifter":
        """
        Load the lifter of these settings, checking the intended use before anything is downloaded.

        Parameters
        ----------
        hub_settings : HubSettings | None
            Hub token, cache and offline mode; None takes ``HubSettings()``. Not combinable with
            ``model_downloader``.
        use_policy : UsePolicy | None
            Intended use to check; None checks nothing. Not combinable with ``model_downloader``.
        model_downloader : ModelDownloader | None
            Downloader with its own cache, policies and hub settings.
        licensing : LicenseExpression | None
            Licensing of a local checkpoint, needed to check a use policy against it.

        Returns
        -------
        PoseLifter
            The lifter.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the architecture of the parameters.
        """
        parameters: LifterParameters = self.build_parameters()

        def open_local(resolved: ResolvedWeights) -> "GraphRuntime":
            return parameters.open_graph(resolved, self)

        loaded: LoadedGraph = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=None,
            model_downloader=DownloaderChoice.of(hub_settings, use_policy, model_downloader),
            licensing=licensing,
            companions=(),
            open_local=open_local,
        )
        return parameters.build_lifter(loaded, self)
