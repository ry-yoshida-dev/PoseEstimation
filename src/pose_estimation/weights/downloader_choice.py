from __future__ import annotations

from file_downloader import FileDownloader
from hugging_face_account import HubSettings
from license_kit import UsePolicy
from model_downloader import ModelDownloader


class DownloaderChoice:
    """
    Choice of the downloader of an estimator.

    The ``ModelDownloader`` of an estimator's ``build``: the caller's own, or one made from hub settings and a use
    policy.
    """

    @staticmethod
    def of(
        hub_settings: HubSettings | None, use_policy: UsePolicy | None, model_downloader: ModelDownloader | None
    ) -> ModelDownloader:
        """
        Choose the downloader.

        Parameters
        ----------
        hub_settings : HubSettings | None
            Hub token, cache and offline mode; None takes ``HubSettings()``.
        use_policy : UsePolicy | None
            Intended use checked before downloading; None checks nothing.
        model_downloader : ModelDownloader | None
            The caller's downloader, which carries its own hub settings and use policy.

        Returns
        -------
        ModelDownloader
            The downloader.

        Raises
        ------
        ValueError
            If ``model_downloader`` is combined with ``hub_settings`` or ``use_policy``.
        """
        if model_downloader is not None:
            if hub_settings is not None or use_policy is not None:
                raise ValueError("pass hub_settings and use_policy through model_downloader, not beside it.")
            return model_downloader
        return ModelDownloader(
            file_downloader=FileDownloader(hub_settings=HubSettings() if hub_settings is None else hub_settings),
            use_policy=use_policy,
        )
