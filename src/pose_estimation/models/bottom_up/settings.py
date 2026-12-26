from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer
from hugging_face_account import HubSettings
from image_container import ChannelOrder
from inference_engine import RuntimeSettings
from license_kit import LicenseExpression, UsePolicy
from model_downloader import ModelDownloader

from ...cropping import CropSampler
from ...images import PixelNormalization
from ...keypoints import StandardLayout
from ...runtime import LoadedGraph, MethodSettingsKey, ModelRuntime
from ...weights import DownloaderChoice
from .method import BottomUpMethod
from .parameter import BottomUpParameters

if TYPE_CHECKING:
    from .estimator import BottomUpPoseEstimator


def _rtmo_pixels() -> PixelNormalization:
    # RTMO's mmdeploy pipeline feeds raw BGR pixels: no normalization and ``to_rgb: false``.
    return PixelNormalization(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), channel_order=ChannelOrder.BGR)


@dataclass(frozen=True, kw_only=True, eq=False)
class BottomUpSettings(RuntimeSettings):
    """
    Everything needed to load and run a one-stage estimator: the ``bottom_up`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``RtmoParameters``), built by ``DataclassInitializer`` and validated on construction; missing fields take their
    defaults, and two settings are equal when they build equal parameters and agree on every other field. The other
    fields are shared by every method; the runtime fields are those of InferenceEngine's ``RuntimeSettings``. The ONNX
    graphs run with ``runtime`` ``onnx`` or ``triton``. The presets under ``config/bottom_up/<method>/`` write every
    field.

    Attributes
    ----------
    method : BottomUpMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass.
    weights : str
        Name of ``PoseWeightsCatalog`` weights, or path of a local ``.onnx`` graph. With ``runtime`` ``triton``, used
        for licensing only.
    layout : StandardLayout
        Keypoint layout the model predicts.
    input_width : int
        Model input width in pixels, a multiple of 32.
    input_height : int
        Model input height in pixels, a multiple of 32.
    pixels : PixelNormalization
        Mean, standard deviation and channel order of the inputs: raw BGR pixels for RTMO.
    sampler : CropSampler
        Which implementation letterboxes images given to the NumPy API.
    max_batch_size : int
        Most images per model call.
    triton_model_name : str | None
        Name of the model on the Triton server for ``runtime`` ``triton``.

    Raises
    ------
    ValueError
        If the parameters are invalid or disagree with catalog weights, a size is not positive or not a multiple of
        32, the method does not run with ``runtime``, or a field of ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: BottomUpMethod = BottomUpMethod.RTMO
    parameters: dict[str, object | None] = field(default_factory=dict)
    weights: str
    layout: StandardLayout = StandardLayout.COCO_17
    input_width: int = 640
    input_height: int = 640
    pixels: PixelNormalization = field(default_factory=_rtmo_pixels)
    sampler: CropSampler = CropSampler.TORCH
    max_batch_size: int = 8
    triton_model_name: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        if self.input_width <= 0 or self.input_height <= 0 or self.input_width % 32 or self.input_height % 32:
            raise ValueError(
                f"the input size must be a positive multiple of 32. got {self.input_width}x{self.input_height}"
            )
        if self.max_batch_size <= 0:
            raise ValueError(f"max_batch_size must be positive. got {self.max_batch_size}")
        parameters: BottomUpParameters = self.build_parameters()
        parameters.check_weights(self.weights)
        ModelRuntime.check(self, parameters.runtimes, self.triton_model_name, self.method.value)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BottomUpSettings):
            return NotImplemented
        return MethodSettingsKey.of(self, self.build_parameters()) == MethodSettingsKey.of(
            other, other.build_parameters()
        )

    def build_parameters(self) -> BottomUpParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        BottomUpParameters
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
    ) -> "BottomUpPoseEstimator":
        """
        Load the estimator of these settings, checking the intended use before anything is downloaded.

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
            Licensing of a local graph, needed to check a use policy against it.

        Returns
        -------
        BottomUpPoseEstimator
            The estimator.

        Raises
        ------
        ValueError
            If ``model_downloader`` is combined with ``hub_settings`` or ``use_policy``.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        parameters: BottomUpParameters = self.build_parameters()
        loaded: LoadedGraph = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=self.triton_model_name,
            model_downloader=DownloaderChoice.of(hub_settings, use_policy, model_downloader),
            licensing=licensing,
            companions=(),
        )
        return parameters.build_estimator(loaded, self)
