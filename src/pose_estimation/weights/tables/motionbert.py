"""
MotionBERT checkpoints.

MotionBERT 3D pose lifting checkpoints of ``walterzhu/MotionBERT`` on the Hugging Face Hub (Apache-2.0, the license of
https://github.com/Walter0807/MotionBERT), pinned to commit 370a919 read in December 2026.

The checkpoints are pickled ``.bin`` files, scanned by ModelDownloader's pickle scanner before loading. Both were
pre-trained on AMASS and Human3.6M (3D, with projected 2D inputs) and PoseTrack18 and InstaVariety (2D)
(``configs/pretrain/MB_pretrain.yaml``, ``docs/pretrain.md``), then fine-tuned on Human3.6M with Stacked Hourglass
detections (``configs/pose3d/MB_ft_h36m.yaml``, ``MB_ft_h36m_global_lite.yaml``).
"""

from file_downloader import HuggingFaceSource, RemoteFile
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

_REPOSITORY: str = "walterzhu/MotionBERT"
_REVISION: str = "370a9196aa3c89198b134c82476143b01c0fb32c"
_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Wentao Zhu, Xiaoxuan Ma, Zhaoyang Liu, Libin Liu, Wayne Wu and Yizhou Wang",
    project_url="https://github.com/Walter0807/MotionBERT",
    paper_url="https://arxiv.org/abs/2210.06551",
)
_DATASETS: tuple[DatasetTerms, ...] = (
    DatasetTerms.HUMAN36M,
    DatasetTerms.AMASS,
    DatasetTerms.POSETRACK18,
    DatasetTerms.INSTAVARIETY,
)


def _checkpoint(name: str, folder: str, size_bytes: int, sha256: str) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{folder}.bin",
                sources=(
                    HuggingFaceSource(
                        repository_id=_REPOSITORY,
                        filename=f"checkpoint/pose3d/{folder}/best_epoch.bin",
                        revision=_REVISION,
                    ),
                ),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.APACHE_2_0,
        origin=_ORIGIN,
        training_datasets=_DATASETS,
    )


MOTIONBERT_WEIGHTS: tuple[ModelWeights, ...] = (
    _checkpoint(
        "motionbert-h36m",
        "FT_MB_release_MB_ft_h36m",
        169958969,
        "597c708bd585646cc6961df057ef73634edb83a4d5c1155d98a4cc0c04e81b98",
    ),
    _checkpoint(
        "motionbert-lite-h36m",
        "FT_MB_lite_MB_ft_h36m_global_lite",
        64099897,
        "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f",
    ),
)
"""MotionBERT and MotionBERT-Lite fine-tuned on Human3.6M."""
