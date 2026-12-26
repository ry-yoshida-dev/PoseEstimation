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

from file_downloader import HuggingFaceSource, RemoteFile
from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

from ...licensing import TrainingData

_VITPOSE: WorkOrigin = WorkOrigin(
    authors="Yufei Xu, Jing Zhang, Qiming Zhang and Dacheng Tao",
    project_url="https://github.com/ViTAE-Transformer/ViTPose",
    paper_url="https://arxiv.org/abs/2204.12484",
)
_VITPOSE_PLUS: WorkOrigin = WorkOrigin(
    authors="Yufei Xu, Jing Zhang, Qiming Zhang and Dacheng Tao",
    project_url="https://github.com/ViTAE-Transformer/ViTPose",
    paper_url="https://arxiv.org/abs/2212.04246",
)
_WEIGHTS_LICENSE: LicenseCombination = LicenseCombination(
    parts=(License.APACHE_2_0.definition, License.CC_BY_NC_4_0.definition)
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


def _hub_file(repository: str, revision: str, filename: str, size_bytes: int, sha256: str) -> RemoteFile:
    return RemoteFile(
        filename=filename,
        sources=(
            HuggingFaceSource(repository_id=f"usyd-community/{repository}", filename=filename, revision=revision),
        ),
        sha256=sha256,
        size_bytes=size_bytes,
    )


VITPOSE_WEIGHTS: tuple[ModelWeights, ...] = (
    ModelWeights(
        name="vitpose-base-simple",
        file=_hub_file(
            "vitpose-base-simple",
            "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
            "model.safetensors",
            343673076,
            "85375373893ddd3641f3912821073e53f5435f9e966e1dca59d004454bfe4fdf",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _COCO),
        origin=_VITPOSE,
        companions=(
            _hub_file(
                "vitpose-base-simple",
                "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45",
                "config.json",
                1798,
                "72fc2f0fc29eef43e87aa0ddd4c1269c5226ae157a99d0057019dd40129fed7c",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-base",
        file=_hub_file(
            "vitpose-base",
            "95be2991424e646950d656bb7fc15ec9be119700",
            "model.safetensors",
            360007012,
            "cd9a4e6cefc33c51ddcc32dd509fc4114b5845256463a69a10ea2dfde402b2f8",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _COCO),
        origin=_VITPOSE,
        companions=(
            _hub_file(
                "vitpose-base",
                "95be2991424e646950d656bb7fc15ec9be119700",
                "config.json",
                1799,
                "488377867b16542e0c0025a0eab646abfd066e67f115ab3ec100e3af49872787",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-base-coco-aic-mpii",
        file=_hub_file(
            "vitpose-base-coco-aic-mpii",
            "1c97abb299207947767d028bf349c543ae06a49f",
            "model.safetensors",
            360007012,
            "5620aff72b72d229f52596d497edd42b0bebeec31b4001285db8fe8d4ab59ef5",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _COCO_AIC_MPII),
        origin=_VITPOSE,
        companions=(
            _hub_file(
                "vitpose-base-coco-aic-mpii",
                "1c97abb299207947767d028bf349c543ae06a49f",
                "config.json",
                1799,
                "488377867b16542e0c0025a0eab646abfd066e67f115ab3ec100e3af49872787",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-plus-small",
        file=_hub_file(
            "vitpose-plus-small",
            "0c30b6534bb621af0162b481176742577264e36e",
            "model.safetensors",
            132619932,
            "f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _VITPOSE_PLUS_DATA),
        origin=_VITPOSE_PLUS,
        companions=(
            _hub_file(
                "vitpose-plus-small",
                "0c30b6534bb621af0162b481176742577264e36e",
                "config.json",
                1846,
                "9a81cb593c0af3c5a7e07bb4ffb4643d6a8163f73b4373d294b4a4997c8abe81",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-plus-base",
        file=_hub_file(
            "vitpose-plus-base",
            "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d",
            "model.safetensors",
            501627628,
            "640225e4a9dd544239f1da0ae36af865a6e76e21e5f33a12656aa7b77fa5a5fa",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _VITPOSE_PLUS_DATA),
        origin=_VITPOSE_PLUS,
        companions=(
            _hub_file(
                "vitpose-plus-base",
                "92be54d7a29e42fad47b6e2ca01dd9e685a61e0d",
                "config.json",
                1823,
                "eeba7e43cd075dd9e24355b5533a128d5abc51d609784b9deb6c8646e07641d5",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-plus-large",
        file=_hub_file(
            "vitpose-plus-large",
            "e211df377e49c89dba508ab3e83ddef13c0832b4",
            "model.safetensors",
            1737705492,
            "8b249f74fca7c90b94adb1ebcdbb32cb424fb4fb3c8c40f54a050ccce972643f",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _VITPOSE_PLUS_DATA),
        origin=_VITPOSE_PLUS,
        companions=(
            _hub_file(
                "vitpose-plus-large",
                "e211df377e49c89dba508ab3e83ddef13c0832b4",
                "config.json",
                2322,
                "4e07052e9e501fbabc2b0a9dd4a70bab094e3e5426b3b5ce62776443f3af208d",
            ),
        ),
    ),
    ModelWeights(
        name="vitpose-plus-huge",
        file=_hub_file(
            "vitpose-plus-huge",
            "9f36d7aec1800d23e97f10c2e74393aee92aa53f",
            "model.safetensors",
            3597730876,
            "0ecb49f1ab0b18cc2f18446b8100442cec88bd99dd53779ad5a7f8c71aa08506",
        ),
        weight_format=WeightFormat.SAFETENSORS,
        license=TrainingData.licensing(_WEIGHTS_LICENSE, _VITPOSE_PLUS_DATA),
        origin=_VITPOSE_PLUS,
        companions=(
            _hub_file(
                "vitpose-plus-huge",
                "9f36d7aec1800d23e97f10c2e74393aee92aa53f",
                "config.json",
                2484,
                "4484df364ec92bd4f8d7e32ca779e1c2d41227cb3f6010b2eb6afd72086deba9",
            ),
        ),
    ),
)
"""Every ViTPose and ViTPose++ checkpoint of the catalog, with its ``config.json``."""
