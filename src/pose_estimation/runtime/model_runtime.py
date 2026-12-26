from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelDownloader

from ..weights import POSE_WEIGHTS


class ModelRuntime:
    """
    Checks the runtime and loads the weights of a pose model, for the settings of all three kinds of models.

    A model supports some of the runtimes of ``RuntimeSettings``; with ``triton`` it is called on a server under
    ``triton_model_name`` and its weights are only assessed for the intended use, otherwise they are resolved to local
    files (downloaded and verified for catalog names) and opened by the model's own loader.
    """

    @staticmethod
    def check_weights(weights: str, weights_license: License | None) -> None:
        """
        Check the weights a settings section names, with the license it declares for local weights.

        Parameters
        ----------
        weights : str
            Catalog name or local path of the weights.
        weights_license : License | None
            License of local weights; catalog weights declare their own.

        Raises
        ------
        ValueError
            If ``weights`` is blank, or a license is given for catalog weights.
        """
        if not weights.strip():
            raise ValueError("weights must not be blank.")
        if weights_license is not None and weights in POSE_WEIGHTS:
            raise ValueError(
                f"{weights} is catalog weights, which declare their own licensing; weights_license is for local ones."
            )

    @staticmethod
    def check(
        settings: RuntimeSettings, runtimes: frozenset[RuntimeKind], triton_model_name: str | None, model: str
    ) -> None:
        """
        Check that a model runs with the configured runtime.

        Parameters
        ----------
        settings : RuntimeSettings
            Settings naming the runtime.
        runtimes : frozenset[RuntimeKind]
            Runtimes the model supports.
        triton_model_name : str | None
            Name of the model on the Triton server.
        model : str
            Name of the model for error messages.

        Raises
        ------
        ValueError
            If the model does not support the runtime, or ``triton`` is configured without ``triton_model_name``.
        """
        if settings.runtime not in runtimes:
            supported: str = " or ".join(sorted(runtime.value for runtime in runtimes))
            raise ValueError(f"{model} runs with the {supported} runtime. got {settings.runtime.value}")
        if settings.runtime is RuntimeKind.TRITON and triton_model_name is None:
            raise ValueError("the triton runtime needs triton_model_name.")

    @staticmethod
    def load(
        settings: RuntimeSettings,
        *,
        weights: str,
        triton_model_name: str | None,
        model_downloader: ModelDownloader,
        weights_license: License | None,
        companions: tuple[str, ...],
        open_local: Callable[[DownloadedModel], GraphRuntime],
    ) -> tuple[GraphRuntime, UseAssessment | None]:
        """
        Open the graph of a model with the configured runtime, checking the intended use before anything is fetched.

        ``weights`` names ``POSE_WEIGHTS`` weights, downloaded and verified, or local weights, assessed against
        ``weights_license``, or against ``license_kit.UNDECLARED_LICENSE`` when none is declared, so that a use
        needing any permission is accepted only when the use policy accepts unspecified uses.

        Parameters
        ----------
        settings : RuntimeSettings
            Device, precision and runtime.
        weights : str
            Catalog name or local path of the weights; with ``triton``, used for the use assessment only.
        triton_model_name : str | None
            Name of the model on the Triton server.
        model_downloader : ModelDownloader
            Downloader with its cache, hub settings and use policy.
        weights_license : License | None
            License of local weights; None assesses them as undeclared.
        companions : tuple[str, ...]
            Companion files of local weights, such as a transformers ``config.json``.
        open_local : Callable[[DownloadedModel], GraphRuntime]
            Loader of the local files.

        Returns
        -------
        tuple[GraphRuntime, UseAssessment | None]
            The graph, and the use assessment, or None without a use policy.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        ValueError
            If a license or companions are given for catalog weights, which declare their own.
        """
        if settings.runtime is RuntimeKind.TRITON:
            assessment: UseAssessment | None = model_downloader.assess(POSE_WEIGHTS, weights, licensing=weights_license)
            return settings.open_graph(Path(), str(triton_model_name)), assessment
        model: DownloadedModel = model_downloader.resolve(
            POSE_WEIGHTS, weights, licensing=weights_license, companions=companions
        )
        return open_local(model), model.assessment
