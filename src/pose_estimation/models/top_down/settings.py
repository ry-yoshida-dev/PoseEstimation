from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer
from hugging_face_account import HubSettings
from inference_engine import RuntimeSettings
from license_kit import LicenseExpression, UsePolicy
from model_downloader import ModelDownloader

from ...cropping import CropSettings
from ...images import PixelNormalization
from ...keypoints import StandardLayout
from ...runtime import LoadedGraph, MethodSettingsKey, ModelRuntime
from ...weights import DownloaderChoice, ResolvedWeights
from .method import TopDownMethod
from .parameter import TopDownParameters

if TYPE_CHECKING:
    from inference_engine import GraphRuntime

    from .estimator import TopDownPoseEstimator


@dataclass(frozen=True, kw_only=True, eq=False)
class TopDownSettings(RuntimeSettings):
    """
    Everything needed to load and run a top-down estimator: the ``top_down`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``VitPoseParameters`` or ``RtmPoseParameters``), built by ``DataclassInitializer`` and validated on
    construction; missing fields take their defaults, and two settings are equal when they build equal parameters
    and agree on every other field. The other fields are shared by every method. ``device``, ``precision``,
    ``runtime``, ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are those of InferenceEngine's
    ``RuntimeSettings``, inherited so that they sit in the section itself: ViTPose runs with ``pytorch``, the
    RTMPose family with ``onnx`` or ``triton``. The presets under ``config/top_down/<method>/`` write every field.

    Attributes
    ----------
    method : TopDownMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass.
    weights : str
        Name of ``PoseWeightsCatalog`` weights, or path of a local file: a ``model.safetensors`` for ViTPose (with
        ``parameters.config_path``), an ``.onnx`` graph otherwise. With ``runtime`` ``triton``, used for licensing only.
    layout : StandardLayout
        Keypoint layout the model predicts.
    input_width : int
        Model input width in pixels.
    input_height : int
        Model input height in pixels.
    cropping : CropSettings
        Padding, pixel alignment and host sampler of the crops.
    pixels : PixelNormalization
        Mean, standard deviation and channel order of the model inputs.
    is_flip_test : bool
        Whether every crop also runs mirrored and the outputs are averaged, mmpose's flip test: about +1 AP for twice
        the model work. The evaluation configs of mmpose and ViTPose enable it; mmdeploy's SDK pipelines do not.
    max_batch_size : int
        Most crops per model call, mirrored ones included; persons of all images are batched together.
    triton_model_name : str | None
        Name of the model on the Triton server for ``runtime`` ``triton``.

    Raises
    ------
    ValueError
        If the parameters are invalid for the method or do not predict ``layout``, a size or the batch size is not
        positive, the method does not run with ``runtime``, or a field of ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: TopDownMethod
    parameters: dict[str, object | None] = field(default_factory=dict)
    weights: str
    layout: StandardLayout
    input_width: int
    input_height: int
    cropping: CropSettings = field(default_factory=CropSettings)
    pixels: PixelNormalization = field(default_factory=PixelNormalization)
    is_flip_test: bool = False
    max_batch_size: int = 64
    triton_model_name: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        if self.max_batch_size < (2 if self.is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {self.max_batch_size}")
        parameters: TopDownParameters = self.build_parameters()
        parameters.check_layout(self.layout)
        ModelRuntime.check(self, parameters.runtimes, self.triton_model_name, self.method.value)

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TopDownSettings):
            return NotImplemented
        return MethodSettingsKey.of(self, self.build_parameters()) == MethodSettingsKey.of(
            other, other.build_parameters()
        )

    def build_parameters(self) -> TopDownParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        TopDownParameters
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
    ) -> "TopDownPoseEstimator":
        """
        Load the estimator of these settings.

        The intended use is checked against the licensing of the weights (the weights license combined with the terms
        of their training data) before anything is downloaded; catalog weights are verified against their digests.

        Parameters
        ----------
        hub_settings : HubSettings | None
            Token, cache directory and offline mode of downloads from the Hugging Face Hub; None takes
            ``HubSettings()``. Not combinable with ``model_downloader``.
        use_policy : UsePolicy | None
            Intended use to check; None checks nothing. Not combinable with ``model_downloader``.
        model_downloader : ModelDownloader | None
            Downloader with its own cache, policies and hub settings; None builds one from ``hub_settings`` and
            ``use_policy``.
        licensing : LicenseExpression | None
            Licensing of local weights, needed to check a use policy against them.

        Returns
        -------
        TopDownPoseEstimator
            The estimator, whose ``use_assessment`` lists what the use requires, such as attribution.

        Raises
        ------
        ValueError
            If ``model_downloader`` is combined with ``hub_settings`` or ``use_policy``.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        """
        from .estimator import TopDownPoseEstimator

        parameters: TopDownParameters = self.build_parameters()

        def open_local(resolved: ResolvedWeights) -> "GraphRuntime":
            return parameters.open_graph(resolved, self, self.layout)

        loaded: LoadedGraph = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=self.triton_model_name,
            model_downloader=DownloaderChoice.of(hub_settings, use_policy, model_downloader),
            licensing=licensing,
            companions=parameters.companions,
            open_local=open_local,
        )
        return TopDownPoseEstimator(
            graph=loaded.graph,
            decoder=parameters.build_decoder(self.input_width, self.input_height),
            layout=self.layout.layout,
            input_width=self.input_width,
            input_height=self.input_height,
            normalization=self.pixels,
            cropping=self.cropping,
            is_flip_test=self.is_flip_test,
            max_batch_size=self.max_batch_size,
            use_assessment=loaded.use_assessment,
        )
