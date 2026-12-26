from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from ...runtime import ModelRuntime
from .method import LifterMethod
from .parameter import LifterParameters

if TYPE_CHECKING:
    from .lifter import PoseLifter


@dataclass(frozen=True, kw_only=True)
class LifterSettings(RuntimeSettings):
    """
    Everything needed to load and run a 3D pose lifter: the ``lifter`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``MotionBertParameters``), built by ``DataclassInitializer`` and validated on construction into
    ``method_parameters``; missing fields take their defaults, and two settings are equal when they build equal
    parameters and agree on every other field. The runtime fields are those of InferenceEngine's ``RuntimeSettings``;
    MotionBERT runs with ``pytorch``. The presets under ``config/lifting/<method>/`` write every field.

    Attributes
    ----------
    method : LifterMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass, as the section writes them; not compared.
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local checkpoint.
    max_batch_size : int
        Most clips per model call, mirrored ones included.
    weights_license : License | None
        License of local weights, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks them as
        undeclared. Catalog weights declare their own, so it must be None for them.
    method_parameters : LifterParameters
        The method's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``weights`` is blank, ``weights_license`` is given for catalog weights,
        ``max_batch_size`` is too small, the method does not run with ``runtime``, or a field of ``RuntimeSettings``
        is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: LifterMethod = LifterMethod.MOTIONBERT
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    max_batch_size: int = 32
    weights_license: License | None = None
    method_parameters: LifterParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        ModelRuntime.check_weights(self.weights, self.weights_license)
        parameters: LifterParameters = DataclassInitializer.build(self.method.parameters_type, self.parameters)
        parameters.check_batch_size(self.max_batch_size)
        ModelRuntime.check(self, parameters.runtimes, None, self.method.value)
        object.__setattr__(self, "method_parameters", parameters)

    def build(self, model_downloader: ModelDownloader | None = None) -> "PoseLifter":
        """
        Load the lifter of these settings, checking the intended use before anything is downloaded.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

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
        parameters: LifterParameters = self.method_parameters
        graph, use_assessment = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=None,
            model_downloader=ModelDownloader() if model_downloader is None else model_downloader,
            weights_license=self.weights_license,
            companions=(),
            open_local=lambda model: parameters.open_graph(model, self),
        )
        return parameters.build_lifter(graph, use_assessment, self)
