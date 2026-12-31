from __future__ import annotations

from pathlib import Path

from inference_engine import ModelRuntime, RuntimeKind, RuntimeSettings
from model_downloader import DownloadedModel, ModelDownloader, WeightsSettings

from ..weights import POSE_WEIGHTS


class PublishedOnnxModelLoader:
    """
    Loads the models OpenMMLab publishes as ONNX files: RTMPose, RTMW, DWPose and RTMO.
    """

    @staticmethod
    def load(
        weights: WeightsSettings,
        triton_model_name: str | None,
        execution: RuntimeSettings,
        model_downloader: ModelDownloader,
    ) -> ModelRuntime:
        """
        Load a model in ONNX Runtime or on a Triton server, once the caller has checked the use of its weights.

        Parameters
        ----------
        weights : WeightsSettings
            ``POSE_WEIGHTS`` weights, or a local ``.onnx`` file. With Triton, nothing is fetched.
        triton_model_name : str | None
            Name of the model on the Triton server, needed with Triton only.
        execution : RuntimeSettings
            Runtime and device.
        model_downloader : ModelDownloader
            Downloader with its cache, Hub settings and use policy.

        Returns
        -------
        ModelRuntime
            The model.

        Raises
        ------
        FileNotFoundError
            If a local file does not exist.
        ValueError
            If the runtime is ``PYTORCH``, Triton is used without ``triton_model_name``, or another runtime with it.
        """
        if triton_model_name is not None and execution.runtime is not RuntimeKind.TRITON:
            raise ValueError(
                f"triton_model_name {triton_model_name!r} needs runtime triton. got {execution.runtime.value}"
            )
        match execution.runtime:
            case RuntimeKind.PYTORCH:
                raise ValueError(
                    f"{weights.name} is an ONNX model, which runs with runtime onnx or triton, not pytorch."
                )
            case RuntimeKind.TRITON:
                if triton_model_name is None:
                    raise ValueError("the triton runtime needs triton_model_name.")
                return execution.open_model(Path(), triton_model_name)
            case RuntimeKind.ONNX:
                model: DownloadedModel = model_downloader.resolve(POSE_WEIGHTS, weights)
                return execution.open_model(model.directory, model.weights_path.name)
