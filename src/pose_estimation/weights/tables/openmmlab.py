"""
ONNX models of RTMPose, RTMW, DWPose and RTMO and checkpoints of RTMW3D published by OpenMMLab.

Archives, sizes and digests were read from ``https://download.openmmlab.com/mmpose/v1/projects/<project>/onnx_sdk/``
in December 2026. Training data comes from the configs and READMEs of mmpose at commit 759b39c: body7 is AI Challenger,
COCO, CrowdPose, Halpe, MPII, PoseTrack18 and sub-JHMDB (``projects/rtmpose/README.md``); the body7-halpe26 models
read COCO from the COCO-WholeBody annotations; Cocktail14 is listed in ``configs/wholebody_2d_keypoint/rtmpose/
cocktail14``; DWPose is trained and distilled on COCO-WholeBody and UBody from an AI Challenger + COCO initialization;
Hand5 is COCO-WholeBody-Hand, OneHand10K, FreiHAND, RHD and Halpe-Hand from the same initialization. Every CSPNeXt
backbone descends from ImageNet-1K weights; RTMO's YOLOX backbone from COCO detection weights.

OpenMMLab publishes RTMW3D as pickled checkpoints only (``projects/rtmpose3d/README.md``), scanned by ModelDownloader's
pickle scanner before loading. They are trained on Cocktail14, the 3D annotations of UBody and InterHand2.6M, and
Human3.6M with the whole-body annotations of H3WB (``projects/rtmpose3d/configs``).
"""

from file_downloader import ArchiveFormat, ArchiveMember, RemoteFile, UrlSource
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, WeightFormat

# Folders of the download server the archives lie in; DWPose is in that of RTMPose.
_PROJECTS_URL: str = "https://download.openmmlab.com/mmpose/v1/projects"
_RTMPOSE_V1_FOLDER: str = "rtmposev1"
_RTMW_FOLDER: str = "rtmw"
_RTMO_FOLDER: str = "rtmo"
_RTMW3D_URL: str = "https://download.openmmlab.com/mmpose/v1/wholebody_3d_keypoint/rtmw3d"

_MMPOSE: str = "https://github.com/open-mmlab/mmpose"
_RTMPOSE: WorkOrigin = WorkOrigin(
    authors="OpenMMLab (Jiang et al.)",
    project_url=f"{_MMPOSE}/tree/main/projects/rtmpose",
    paper_url="https://arxiv.org/abs/2303.07399",
)
_RTMW: WorkOrigin = WorkOrigin(
    authors="OpenMMLab (Jiang et al.)",
    project_url=f"{_MMPOSE}/tree/main/projects/rtmpose",
    paper_url="https://arxiv.org/abs/2407.08634",
)
_RTMW3D: WorkOrigin = WorkOrigin(
    authors="OpenMMLab (Jiang et al.)",
    project_url=f"{_MMPOSE}/tree/main/projects/rtmpose3d",
    paper_url="https://arxiv.org/abs/2407.08634",
)
_DWPOSE: WorkOrigin = WorkOrigin(
    authors="IDEA Research and OpenMMLab (Yang et al.)",
    project_url="https://github.com/IDEA-Research/DWPose",
    paper_url="https://arxiv.org/abs/2307.15880",
)
_RTMO: WorkOrigin = WorkOrigin(
    authors="OpenMMLab (Lu et al.)",
    project_url=f"{_MMPOSE}/tree/main/projects/rtmo",
    paper_url="https://arxiv.org/abs/2312.07526",
)

type _Datasets = tuple[DatasetTerms, ...]

_BODY7: _Datasets = (
    DatasetTerms.COCO,
    DatasetTerms.AI_CHALLENGER,
    DatasetTerms.CROWDPOSE,
    DatasetTerms.MPII_HUMAN_POSE,
    DatasetTerms.JHMDB,
    DatasetTerms.HALPE,
    DatasetTerms.POSETRACK18,
)
_CSPNEXT_BODY7: _Datasets = (*_BODY7, DatasetTerms.IMAGENET_1K)
_HALPE26: _Datasets = (*_CSPNEXT_BODY7, DatasetTerms.COCO_WHOLEBODY)
_COCKTAIL14: _Datasets = (
    *_HALPE26,
    DatasetTerms.UBODY,
    DatasetTerms.HUMAN_ART,
    DatasetTerms.WFLW,
    DatasetTerms.IBUG_300W,
    DatasetTerms.COFW,
    DatasetTerms.LAPA,
    DatasetTerms.INTERHAND2_6M,
)
_UCOCO: _Datasets = (
    DatasetTerms.COCO,
    DatasetTerms.COCO_WHOLEBODY,
    DatasetTerms.UBODY,
    DatasetTerms.AI_CHALLENGER,
    DatasetTerms.IMAGENET_1K,
)
_HAND5: _Datasets = (
    DatasetTerms.COCO,
    DatasetTerms.COCO_WHOLEBODY,
    DatasetTerms.ONEHAND10K,
    DatasetTerms.FREIHAND,
    DatasetTerms.RENDERED_HAND_POSE,
    DatasetTerms.HALPE,
    DatasetTerms.AI_CHALLENGER,
    DatasetTerms.IMAGENET_1K,
)


def _onnx_model(
    name: str, folder: str, archive: str, size_bytes: int, sha256: str, datasets: _Datasets, origin: WorkOrigin
) -> ModelWeights:
    # Every zip holds the model mmdeploy exported with a dynamic batch axis; those of RTMPose v1 nest it in a folder.
    member: str = f"20230831/rtmpose_onnx/{archive}/end2end.onnx" if folder == _RTMPOSE_V1_FOLDER else "end2end.onnx"
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{archive}.zip",
                sources=(UrlSource(url=f"{_PROJECTS_URL}/{folder}/onnx_sdk/{archive}.zip"),),
                sha256=sha256,
                size_bytes=size_bytes,
                archive_member=ArchiveMember(path=member, archive_format=ArchiveFormat.ZIP),
            ),
        ),
        weight_format=WeightFormat.ONNX,
        weights_license=License.APACHE_2_0,
        origin=origin,
        training_datasets=datasets,
    )


def _rtmw3d_checkpoint(name: str, checkpoint: str, size_bytes: int, sha256: str) -> ModelWeights:
    return ModelWeights(
        name=name,
        files=(
            RemoteFile(
                filename=f"{checkpoint}.pth",
                sources=(UrlSource(url=f"{_RTMW3D_URL}/{checkpoint}.pth"),),
                sha256=sha256,
                size_bytes=size_bytes,
            ),
        ),
        weight_format=WeightFormat.PICKLE,
        weights_license=License.APACHE_2_0,
        origin=_RTMW3D,
        training_datasets=(*_COCKTAIL14, DatasetTerms.HUMAN36M),
    )


OPENMMLAB_WEIGHTS: tuple[ModelWeights, ...] = (
    _onnx_model(
        name="rtmpose-t-body7-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504",
        size_bytes=12547710,
        sha256="937003a70832d9cc34ea16927f504792f3133e92dda1b9c626236bbbe9e805cb",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-s-body7-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504",
        size_bytes=20496303,
        sha256="7673922e531014906ca4f0f239b7e233b740146a10b632deaa2a28d45470d802",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-m-body7-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504",
        size_bytes=50799818,
        sha256="f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-m-body7-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504",
        size_bytes=51280419,
        sha256="fc6a8ccabf7a1b1c1e851e8199af5d34167757a34c59a0bc0685a0476f559096",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-l-body7-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504",
        size_bytes=103235246,
        sha256="121f42bf3f3e28f2cf254696ae649e58459513f65d2b4580959b688c0b2c8302",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-l-body7-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504",
        size_bytes=103712404,
        sha256="fed40dcfafdbadaebaa9681569f6594220313bd90f29d8ff039256076745f349",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-x-body7-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629",
        size_bytes=184294200,
        sha256="1174dd5ccf780501835017eb7376a93fc202238457549a8af8f6aa6d44ae548a",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-t-body7-halpe26-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605",
        size_bytes=13179169,
        sha256="de5fa6ef754e1b19a0f8199d53affef122813e30c580c48be87fcf86c4ec47a7",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-s-body7-halpe26-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605",
        size_bytes=21371025,
        sha256="0b3d2545ab048c403c3824af8320f0842c52570f5bc1b6745087749f4fef3a28",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-m-body7-halpe26-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605",
        size_bytes=52089522,
        sha256="55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-m-body7-halpe26-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605",
        size_bytes=52570979,
        sha256="cfc24220053eae5a654319661bd04acd62d9e4ab960673e0c955f45c40bfaadd",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-l-body7-halpe26-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605",
        size_bytes=104981673,
        sha256="5a30a83a9836b3cb0c1b036ca905eac9e21e9a5c795f5301a8f4843fb7ad76ba",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-l-body7-halpe26-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605",
        size_bytes=105440684,
        sha256="03a66ae0aba2130723f96ab30542226e2a48782bd121ff1d8948bd50252e14c2",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmpose-x-body7-halpe26-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606",
        size_bytes=186431237,
        sha256="0c33d9ba030e7011686e6a7f48fd85df383378216f2f5765ae389c1828685e68",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmw-m-s-cocktail14-256x192",
        folder=_RTMW_FOLDER,
        archive="rtmw-dw-m-s_simcc-cocktail14_270e-256x192_20231122",
        size_bytes=58100176,
        sha256="a5c2bcd897a654e99df2e04e2a24724aea79f668d4d2a44f9146063ddccc27a3",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    _onnx_model(
        name="rtmw-x-l-cocktail14-256x192",
        folder=_RTMW_FOLDER,
        archive="rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122",
        size_bytes=212739469,
        sha256="1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    _onnx_model(
        name="rtmw-x-l-cocktail14-384x288",
        folder=_RTMW_FOLDER,
        archive="rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122",
        size_bytes=213433855,
        sha256="a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    _onnx_model(
        name="dwpose-t-ucoco-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728",
        size_bytes=20678381,
        sha256="c7ea887c39daf391aad84d7b62a8f66ecdd8ac76a313688006159544bb45a978",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    _onnx_model(
        name="dwpose-s-ucoco-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728",
        size_bytes=31357652,
        sha256="4608671d47b7693a55601cbac109cbdd612553d7864666292b955c62e14ad66a",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    _onnx_model(
        name="dwpose-m-ucoco-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728",
        size_bytes=66976066,
        sha256="a4e4d56e9dc043e2171c73f5918f334509a47fde60182c1961370c7160334ac0",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    _onnx_model(
        name="dwpose-l-ucoco-256x192",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728",
        size_bytes=124834650,
        sha256="aac5bed5adac364cee69e067c5272643c1a881e9e8890572c9ace24fb50c13da",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    _onnx_model(
        name="dwpose-l-ucoco-384x288",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728",
        size_bytes=125375567,
        sha256="b06f1bc598ddbdb5008a61f4a411aa11ed331370b4f7f438126d6d99e168d147",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    _onnx_model(
        name="rtmpose-m-hand5-256x256",
        folder=_RTMPOSE_V1_FOLDER,
        archive="rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320",
        size_bytes=51270352,
        sha256="45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d",
        datasets=_HAND5,
        origin=_RTMPOSE,
    ),
    _onnx_model(
        name="rtmo-t-body7-416x416",
        folder=_RTMO_FOLDER,
        archive="rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219",
        size_bytes=25248869,
        sha256="6c71dea1d9d948917f2c562d58c881e4a11d7c8ce335d2920bcaa73d75e7c898",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    _onnx_model(
        name="rtmo-s-body7-640x640",
        folder=_RTMO_FOLDER,
        archive="rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211",
        size_bytes=36442532,
        sha256="3da7ad88b209f9da8be87ba5c325610639af04de3b5c8a96649b98cd9e2848a2",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    _onnx_model(
        name="rtmo-m-body7-640x640",
        folder=_RTMO_FOLDER,
        archive="rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211",
        size_bytes=82659451,
        sha256="6b9d3be1323cc030444f731bbe593ea61f59b9481e23da2f8b60cb4b72136e16",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    _onnx_model(
        name="rtmo-l-body7-640x640",
        folder=_RTMO_FOLDER,
        archive="rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211",
        size_bytes=163241029,
        sha256="17b361174d759d974879f9fb46d564ae658d004bfa070e6f1c9ad275d3fd6b87",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    _rtmw3d_checkpoint(
        "rtmw3d-l-cocktail14-384x288",
        "rtmw3d-l_8xb64_cocktail14-384x288-794dbc78_20240626",
        230771611,
        "794dbc78b04a43d81781f8ab0eba5b24f3dd5d71aaf6ae253940424159fb81ed",
    ),
    _rtmw3d_checkpoint(
        "rtmw3d-x-cocktail14-384x288",
        "rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626",
        370283682,
        "b0a0eab7ca501e2c88028fe1cfd78b50c7130e220d39541da7f669e5de25e6ca",
    ),
)
"""Every OpenMMLab model of the catalog."""
