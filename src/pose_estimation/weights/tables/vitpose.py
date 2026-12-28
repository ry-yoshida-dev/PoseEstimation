"""
ViTPose and ViTPose++ checkpoints.

ViTPose and ViTPose++ checkpoints converted to transformers by the ViTPose authors (``usyd-community`` on the Hugging
Face Hub, Apache-2.0 model cards), pinned to the commits read in December 2026; digests are the Hub's LFS object ids.

Training data follows the ViTPose README (https://github.com/ViTAE-Transformer/ViTPose): the single-task models are
trained on COCO, ``vitpose-base-coco-aic-mpii`` on COCO, AI Challenger and MPII, and ViTPose++ on COCO, AI Challenger,
MPII, AP-10K, APT-36K and COCO-WholeBody. Every backbone is initialized from MAE weights pre-trained on ImageNet-1K,
released under CC BY-NC 4.0 (https://github.com/facebookresearch/mae/blob/main/LICENSE), which is combined with the
Apache-2.0 of the checkpoints.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_OWNER: str = "usyd-community"
_AUTHORS: str = "Yufei Xu, Jing Zhang, Qiming Zhang and Dacheng Tao"
_PROJECT_URL: str = "https://github.com/ViTAE-Transformer/ViTPose"
_WEIGHTS_LICENSE: LicenseCombination = LicenseCombination(parts=(License.APACHE_2_0, License.CC_BY_NC_4_0))
_VITPOSE: TransformersWeightsFactory = TransformersWeightsFactory(
    owner=_OWNER,
    origin=WorkOrigin(
        authors=_AUTHORS,
        project_url=_PROJECT_URL,
        paper_url="https://arxiv.org/abs/2204.12484",
    ),
    weights_license=_WEIGHTS_LICENSE,
)
_VITPOSE_PLUS: TransformersWeightsFactory = TransformersWeightsFactory(
    owner=_OWNER,
    origin=WorkOrigin(
        authors=_AUTHORS,
        project_url=_PROJECT_URL,
        paper_url="https://arxiv.org/abs/2212.04246",
    ),
    weights_license=_WEIGHTS_LICENSE,
)

type _Datasets = tuple[DatasetTerms, ...]

_COCO: _Datasets = (DatasetTerms.COCO, DatasetTerms.IMAGENET_1K)
_COCO_AIC_MPII: _Datasets = (*_COCO, DatasetTerms.AI_CHALLENGER, DatasetTerms.MPII_HUMAN_POSE)
_VITPOSE_PLUS_DATA: _Datasets = (
    *_COCO_AIC_MPII,
    DatasetTerms.AP_10K,
    DatasetTerms.APT_36K,
    DatasetTerms.COCO_WHOLEBODY,
)

VITPOSE_WEIGHTS: tuple[ModelWeights, ...] = (
    _VITPOSE.weights(
        "vitpose-base-simple",
        "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",
                size_bytes=343673076,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="72fc2f0fc29eef43e87aa0ddd4c1269c5226ae157a99d0057019dd40129fed7c",
                size_bytes=1798,
            ),
        ),
        _COCO,
    ),
    _VITPOSE.weights(
        "vitpose-base",
        "95be2991424e646950d656bb7fc15ec9be119700",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="cd9a4e6cefc33c51ddcc32dd509fc4114b5845256463a69a10ea2dfde402b2f8",
                size_bytes=360007012,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="488377867b16542e0c0025a0eab646abfd066e67f115ab3ec100e3af49872787",
                size_bytes=1799,
            ),
        ),
        _COCO,
    ),
    _VITPOSE.weights(
        "vitpose-base-coco-aic-mpii",
        "1c97abb299207947767d028bf349c543ae06a49f",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="5620aff72b72d229f52596d497edd42b0bebeec31b4001285db8fe8d4ab59ef5",
                size_bytes=360007012,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="488377867b16542e0c0025a0eab646abfd066e67f115ab3ec100e3af49872787",
                size_bytes=1799,
            ),
        ),
        _COCO_AIC_MPII,
    ),
    _VITPOSE_PLUS.weights(
        "vitpose-plus-small",
        "0c30b6534bb621af0162b481176742577264e36e",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",
                size_bytes=132619932,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="9a81cb593c0af3c5a7e07bb4ffb4643d6a8163f73b4373d294b4a4997c8abe81",
                size_bytes=1846,
            ),
        ),
        _VITPOSE_PLUS_DATA,
    ),
    _VITPOSE_PLUS.weights(
        "vitpose-plus-base",
        "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="640225e4a9dd544239f1da0ae36af865a6e76e21e5f33a12656aa7b77fa5a5fa",
                size_bytes=501627628,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="eeba7e43cd075dd9e24355b5533a128d5abc51d609784b9deb6c8646e07641d5",
                size_bytes=1823,
            ),
        ),
        _VITPOSE_PLUS_DATA,
    ),
    _VITPOSE_PLUS.weights(
        "vitpose-plus-large",
        "e211df377e49c89dba508ab3e83ddef13c0832b4",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="8b249f74fca7c90b94adb1ebcdbb32cb424fb4fb3c8c40f54a050ccce972643f",
                size_bytes=1737705492,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="4e07052e9e501fbabc2b0a9dd4a70bab094e3e5426b3b5ce62776443f3af208d",
                size_bytes=2322,
            ),
        ),
        _VITPOSE_PLUS_DATA,
    ),
    _VITPOSE_PLUS.weights(
        "vitpose-plus-huge",
        "9f36d7aec1800d23e97f10c2e74393aee92aa53f",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506",
                size_bytes=3597730876,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="4484df364ec92bd4f8d7e32ca779e1c2d41227cb3f6010b2eb6afd72086deba9",
                size_bytes=2484,
            ),
        ),
        _VITPOSE_PLUS_DATA,
    ),
)
"""Every ViTPose and ViTPose++ checkpoint of the catalog, with its ``config.json``."""
