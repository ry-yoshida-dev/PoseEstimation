from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from ...images import PixelNormalization
from ...keypoints import BodyPart, KeypointLayout, StandardLayout
from ...runtime import ModelRuntime
from .crop_settings import CropSettings
from .method import TopDownMethod
from .parameter import TopDownParameters

if TYPE_CHECKING:
    from .estimator import TopDownPoseEstimator


@dataclass(frozen=True, kw_only=True)
class TopDownSettings(RuntimeSettings):
    """
    Everything needed to load and run a top-down estimator: the ``top_down`` section of a configuration.

    ``method`` names the model family and ``parameters`` holds the fields of that method's parameter dataclass only
    (``VitPoseParameters`` or ``RtmPoseParameters``), built by ``DataclassInitializer`` and validated on construction
    into ``method_parameters``; missing fields take their defaults, and two settings are equal when they build equal
    parameters and agree on every other field. The other fields are shared by every method. ``device``, ``precision``,
    ``runtime``, ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are those of InferenceEngine's
    ``RuntimeSettings``, inherited so that they sit in the section itself: ViTPose runs with ``pytorch``, the RTMPose
    family with ``onnx`` or ``triton``. The presets under ``config/top_down/<method>/`` write every field.

    Attributes
    ----------
    method : TopDownMethod
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter dataclass, as the section writes them; not compared.
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local file: a ``model.safetensors`` for ViTPose (with
        ``parameters.config_path``), an ``.onnx`` graph otherwise. With ``runtime`` ``triton``, used for licensing only.
    layout : StandardLayout
        Keypoint layout the model predicts.
    body_parts : tuple[str, ...]
        Body parts the results hold, by ``BodyPart`` value such as ``[face, right_hand]``; empty holds every keypoint.
        The model still estimates every keypoint; the results then hold the union of the parts in layout order, while
        person scores and boxes stay those of the whole person.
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
    weights_license : License | None
        License of local weights, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks them as
        undeclared. Catalog weights declare their own, so it must be None for them.
    method_parameters : TopDownParameters
        The method's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid for the method or do not predict ``layout``, ``body_parts`` holds an unknown name
        or a part ``layout`` does not define, a size or the batch size is not positive, ``weights`` is blank,
        ``weights_license`` is given for catalog weights, the method does not run with ``runtime``, or a field of
        ``RuntimeSettings`` is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    method: TopDownMethod
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    layout: StandardLayout
    body_parts: tuple[str, ...] = ()
    input_width: int
    input_height: int
    cropping: CropSettings = field(default_factory=CropSettings)
    pixels: PixelNormalization = field(default_factory=PixelNormalization)
    is_flip_test: bool = False
    max_batch_size: int = 64
    triton_model_name: str | None = None
    weights_license: License | None = None
    method_parameters: TopDownParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        ModelRuntime.check_weights(self.weights, self.weights_license)
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        if self.max_batch_size < (2 if self.is_flip_test else 1):
            raise ValueError(f"max_batch_size is too small. got {self.max_batch_size}")
        parameters: TopDownParameters = DataclassInitializer.build(self.method.parameters_type, self.parameters)
        parameters.check_layout(self.layout)
        ModelRuntime.check(self, parameters.runtimes, self.triton_model_name, self.method.value)
        object.__setattr__(self, "method_parameters", parameters)

    @property
    def output_layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results: ``layout`` restricted to ``body_parts``.

        Returns
        -------
        KeypointLayout
            The restricted layout, or the whole one when ``body_parts`` is empty.
        """
        return self.layout.layout.restricted_to(BodyPart.from_names(self.body_parts))

    def build(self, model_downloader: ModelDownloader | None = None) -> "TopDownPoseEstimator":
        """
        Load the estimator of these settings.

        The intended use is checked against the licensing of the weights (the weights license combined with the terms
        of their training data) before anything is downloaded; catalog weights are verified against their digests.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        TopDownPoseEstimator
            The estimator, whose ``use_assessment`` lists what the use requires, such as attribution.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        """
        from .estimator import TopDownPoseEstimator

        parameters: TopDownParameters = self.method_parameters
        graph, use_assessment = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=self.triton_model_name,
            model_downloader=ModelDownloader() if model_downloader is None else model_downloader,
            weights_license=self.weights_license,
            companions=parameters.companions,
            open_local=lambda model: parameters.open_graph(model, self, self.layout),
        )
        return TopDownPoseEstimator(
            graph=graph,
            decoder=parameters.build_decoder(self.input_width, self.input_height),
            layout=self.output_layout,
            input_width=self.input_width,
            input_height=self.input_height,
            normalization=self.pixels,
            cropping=self.cropping,
            is_flip_test=self.is_flip_test,
            max_batch_size=self.max_batch_size,
            use_assessment=use_assessment,
        )
