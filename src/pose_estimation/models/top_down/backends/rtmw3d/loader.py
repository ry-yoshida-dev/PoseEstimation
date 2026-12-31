from __future__ import annotations

from pathlib import Path

from inference_engine import ModelRuntime, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader
from model_loader import StateDictLoader

from .....weights import POSE_WEIGHTS
from ...settings import TopDownSettings
from .export import ExportedRtmw3dModels
from .keypoint_decoder import Rtmw3dKeypointDecoder
from .network import Rtmw3dNetwork
from .parameters import Rtmw3dParameters


class Rtmw3dLoader:
    """
    Opens RTMW3D for ``TopDownLoader``: a checkpoint run by PyTorch, or its export run by ONNX Runtime or Triton.
    """

    @classmethod
    def load(
        cls,
        settings: TopDownSettings,
        parameters: Rtmw3dParameters,
        decoder: Rtmw3dKeypointDecoder,
        model_downloader: ModelDownloader,
    ) -> tuple[ModelRuntime, LicenseExpression]:
        """
        Open the model of the settings.

        Parameters
        ----------
        settings : TopDownSettings
            Settings with the ``rtmw3d`` backend.
        parameters : Rtmw3dParameters
            Their ``backend_parameters``.
        decoder : Rtmw3dKeypointDecoder
            Decoder reading the outputs of the model.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        tuple[ModelRuntime, LicenseExpression]
            The model from normalized crops to column, row and depth scores, and the license of its weights.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist, or the directory holds no RTMW3D export.
        RuntimeError
            If the checkpoint does not match the parameters, the layout or the input size.
        ValueError
            If the settings do not describe the export, or ``triton_model_name`` is given.
        """
        if settings.triton_model_name is not None:
            raise ValueError("RTMW3D exports record their Triton model name; triton_model_name must be null.")
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            network: Rtmw3dNetwork = cls.load_network(settings, parameters, model_downloader)
            placement: TorchDevicePlacement = TorchDevicePlacement(
                settings.execution.device, settings.execution.precision
            )
            return (
                TorchModelRuntime(network, placement, (network.INPUT_NAME,), decoder.output_names),
                model_downloader.check_use(POSE_WEIGHTS, settings.weights),
            )
        directory: Path = Path(settings.weights.name).expanduser()
        exported_models: ExportedRtmw3dModels = ExportedRtmw3dModels.read(directory)
        if (exported_models.input_width, exported_models.input_height) != (settings.input_width, settings.input_height):
            raise ValueError(
                f"{directory} takes crops of {exported_models.input_width}x{exported_models.input_height}, "
                + f"not {settings.input_width}x{settings.input_height}."
            )
        return exported_models.open_model(directory, settings.execution, settings.weights, model_downloader)

    @staticmethod
    def load_network(
        settings: TopDownSettings, parameters: Rtmw3dParameters, model_downloader: ModelDownloader
    ) -> Rtmw3dNetwork:
        """
        Load a checkpoint strictly, to run or to export it.

        Parameters
        ----------
        settings : TopDownSettings
            Settings with the ``rtmw3d`` backend.
        parameters : Rtmw3dParameters
            Their ``backend_parameters``.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        Rtmw3dNetwork
            The network, on the CPU in evaluation mode.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        model_downloader.UnsafePickleError
            If the pickled checkpoint imports anything but data.
        RuntimeError
            If the checkpoint does not match the parameters, the layout or the input size.
        ValueError
            If a side of the input is not a multiple of the stride of the network.
        """
        network: Rtmw3dNetwork = Rtmw3dNetwork(
            parameters.architecture,
            settings.layout.layout.size,
            settings.input_width,
            settings.input_height,
            (
                round(settings.input_width * parameters.simcc_split_ratio),
                round(settings.input_height * parameters.simcc_split_ratio),
                parameters.depth_bin_count,
            ),
        )
        model: DownloadedModel = model_downloader.resolve(POSE_WEIGHTS, settings.weights)
        # OpenMMLab saved the checkpoints in the format of PyTorch before 1.6.
        checkpoint: StateDictLoader = StateDictLoader(is_state_key_required=True, is_legacy_format_allowed=True)
        network.load_state_dict(checkpoint.load(model.weights_path), strict=True)
        return network.eval()
