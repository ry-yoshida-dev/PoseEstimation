from __future__ import annotations

from inference_engine import ModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader

from ...weights import POSE_WEIGHTS
from ..published_onnx_loader import PublishedOnnxModelLoader
from .estimator import RtmoPoseEstimator
from .settings import BottomUpSettings


class BottomUpLoader:
    """
    Loads the RTMO estimator of its settings.
    """

    @staticmethod
    def load(settings: BottomUpSettings, model_downloader: ModelDownloader | None = None) -> RtmoPoseEstimator:
        """
        Load an estimator, checking the settings and the intended use before anything is downloaded.

        Parameters
        ----------
        settings : BottomUpSettings
            Weights, input and how the estimator runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings, use policy, format policy and cache; None takes ``ModelDownloader()``,
            which checks no use.

        Returns
        -------
        RtmoPoseEstimator
            The estimator.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If a local model does not exist.
        ValueError
            If ``execution.runtime`` is ``PYTORCH``, Triton is used without ``triton_model_name``, or a license is
            given for catalog weights.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        license: LicenseExpression = downloader.check_use(POSE_WEIGHTS, settings.weights)
        model: ModelRuntime = PublishedOnnxModelLoader.load(
            settings.weights, settings.triton_model_name, settings.execution, downloader
        )
        return RtmoPoseEstimator(settings=settings, model=model, license=license)
