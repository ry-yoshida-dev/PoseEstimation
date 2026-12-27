from dataclasses import dataclass, field
from pathlib import Path

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from ...keypoints import BodyPart, KeypointLayout
from ...runtime import ModelRuntime, PoseExportManifest
from .backends.backend import LifterBackend
from .backends.motionbert import MotionBertLifter, MotionBertParameters


@dataclass(frozen=True, kw_only=True)
class LifterSettings(RuntimeSettings):
    """
    Everything needed to load and run a 3D pose lifter: the ``lifter`` section of a configuration.

    ``backend`` names the model family and ``parameters`` holds the fields of that backend's parameter dataclass only
    (``MotionBertParameters``), built by ``DataclassInitializer`` and validated on construction into
    ``backend_parameters``; missing fields take their defaults, and two settings are equal when they build equal
    parameters and agree on every other field. The runtime fields are those of InferenceEngine's ``RuntimeSettings``;
    MotionBERT runs with ``pytorch``, or once ``MotionBertExporter`` has exported it with ``onnx`` or ``triton``. The
    presets under ``config/lifting/<backend>/`` write every field.

    Attributes
    ----------
    backend : LifterBackend
        Model family, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; not compared.
    weights : str
        Name of ``POSE_WEIGHTS`` weights, or path of a local checkpoint; the export directory with ``onnx`` or
        ``triton``.
    max_batch_size : int
        Most clips per model call, mirrored ones included.
    body_parts : tuple[str, ...]
        Body parts the 3D poses hold, by ``BodyPart`` value such as ``[right_arm]``; empty holds every keypoint. The
        lifter still needs the whole Human3.6M skeleton as its input, so ``body_parts`` of the 2D estimator feeding it
        must be empty.
    weights_license : License | None
        License of local weights, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks them as
        undeclared. Catalog weights declare their own, so it must be None for them. For an export, it applies to the
        weights the export was made from.
    backend_parameters : MotionBertParameters
        The backend's parameter dataclass built from ``parameters``, compared in their place; not a section field.

    Raises
    ------
    ValueError
        If the parameters are invalid, ``body_parts`` holds an unknown name or a part Human3.6M-17 does not define,
        ``weights`` is blank, ``weights_license`` is given for catalog weights,
        ``max_batch_size`` is too small, the backend does not run with ``runtime``, or a field of ``RuntimeSettings``
        is invalid.
    TypeError
        If a parameter has a value of another type.
    """

    backend: LifterBackend = LifterBackend.MOTIONBERT
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    max_batch_size: int = 32
    body_parts: tuple[str, ...] = ()
    weights_license: License | None = None
    backend_parameters: MotionBertParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.output_layout  # Reports unknown or unsupported body parts.
        ModelRuntime.check_weights(self.weights, self.weights_license)
        parameters: MotionBertParameters = DataclassInitializer.build(self.backend.parameters_type, self.parameters)
        parameters.check_batch_size(self.max_batch_size)
        ModelRuntime.check(self, parameters.runtimes, None, self.backend.value)
        object.__setattr__(self, "backend_parameters", parameters)

    @property
    def output_layout(self) -> KeypointLayout:
        """
        Keypoint layout of the results: Human3.6M-17 restricted to ``body_parts``.

        Returns
        -------
        KeypointLayout
            The restricted layout, or the whole one when ``body_parts`` is empty.
        """
        return MotionBertLifter.LAYOUT.layout.restricted_to(BodyPart.from_names(self.body_parts))

    def build(self, model_downloader: ModelDownloader | None = None) -> MotionBertLifter:
        """
        Load the lifter of these settings, checking the intended use before anything is downloaded.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        MotionBertLifter
            The lifter.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the architecture of the parameters.
        FileNotFoundError
            If local weights do not exist, or the export directory has no manifest.
        ValueError
            If the export was made for another runtime, or from a network of another architecture.
        """
        parameters: MotionBertParameters = self.backend_parameters
        manifest: PoseExportManifest | None = None
        if self.runtime is not RuntimeKind.PYTORCH:
            manifest = parameters.read_export(Path(self.weights).expanduser())
        graph, use_assessment = ModelRuntime.load(
            self,
            weights=self.weights,
            triton_model_name=None,
            model_downloader=ModelDownloader() if model_downloader is None else model_downloader,
            weights_license=self.weights_license,
            companions=(),
            open_local=lambda model: parameters.open_graph(model, self),
            manifest=manifest,
        )
        return parameters.build_lifter(graph, use_assessment, self)
