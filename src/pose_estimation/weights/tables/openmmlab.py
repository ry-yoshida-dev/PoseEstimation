"""
ONNX graphs of RTMPose, RTMW, DWPose and RTMO published by OpenMMLab.

Archives, sizes and digests were read from ``https://download.openmmlab.com/mmpose/v1/projects/<project>/onnx_sdk/``
in December 2026. Training data comes from the configs and READMEs of mmpose at commit 759b39c: body7 is AI Challenger,
COCO, CrowdPose, Halpe, MPII, PoseTrack18 and sub-JHMDB (``projects/rtmpose/README.md``); the body7-halpe26 models
read COCO from the COCO-WholeBody annotations; Cocktail14 is listed in ``configs/wholebody_2d_keypoint/rtmpose/
cocktail14``; DWPose is trained and distilled on COCO-WholeBody and UBody from an AI Challenger + COCO initialization;
Hand5 is COCO-WholeBody-Hand, OneHand10K, FreiHAND, RHD and Halpe-Hand from the same initialization. Every CSPNeXt
backbone descends from ImageNet-1K weights; RTMO's YOLOX backbone from COCO detection weights.
"""

from license_kit import DatasetTerms, WorkOrigin
from model_downloader import ModelWeights

from ..openmmlab_onnx_archive import OpenMmlabOnnxArchive
from ..openmmlab_project import OpenMmlabProject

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

OPENMMLAB_ARCHIVES: tuple[OpenMmlabOnnxArchive, ...] = (
    OpenMmlabOnnxArchive(
        name="rtmpose-t-body7-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504",
        is_nested=True,
        size_bytes=12547710,
        sha256="937003a70832d9cc34ea16927f504792f3133e92dda1b9c626236bbbe9e805cb",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-s-body7-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504",
        is_nested=True,
        size_bytes=20496303,
        sha256="7673922e531014906ca4f0f239b7e233b740146a10b632deaa2a28d45470d802",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-m-body7-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504",
        is_nested=True,
        size_bytes=50799818,
        sha256="f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-m-body7-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504",
        is_nested=True,
        size_bytes=51280419,
        sha256="fc6a8ccabf7a1b1c1e851e8199af5d34167757a34c59a0bc0685a0476f559096",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-l-body7-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504",
        is_nested=True,
        size_bytes=103235246,
        sha256="121f42bf3f3e28f2cf254696ae649e58459513f65d2b4580959b688c0b2c8302",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-l-body7-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504",
        is_nested=True,
        size_bytes=103712404,
        sha256="fed40dcfafdbadaebaa9681569f6594220313bd90f29d8ff039256076745f349",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-x-body7-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629",
        is_nested=True,
        size_bytes=184294200,
        sha256="1174dd5ccf780501835017eb7376a93fc202238457549a8af8f6aa6d44ae548a",
        datasets=_CSPNEXT_BODY7,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-t-body7-halpe26-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-t_simcc-body7_pt-body7-halpe26_700e-256x192-6020f8a6_20230605",
        is_nested=True,
        size_bytes=13179169,
        sha256="de5fa6ef754e1b19a0f8199d53affef122813e30c580c48be87fcf86c4ec47a7",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-s-body7-halpe26-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-s_simcc-body7_pt-body7-halpe26_700e-256x192-7f134165_20230605",
        is_nested=True,
        size_bytes=21371025,
        sha256="0b3d2545ab048c403c3824af8320f0842c52570f5bc1b6745087749f4fef3a28",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-m-body7-halpe26-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605",
        is_nested=True,
        size_bytes=52089522,
        sha256="55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-m-body7-halpe26-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-body7_pt-body7-halpe26_700e-384x288-89e6428b_20230605",
        is_nested=True,
        size_bytes=52570979,
        sha256="cfc24220053eae5a654319661bd04acd62d9e4ab960673e0c955f45c40bfaadd",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-l-body7-halpe26-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605",
        is_nested=True,
        size_bytes=104981673,
        sha256="5a30a83a9836b3cb0c1b036ca905eac9e21e9a5c795f5301a8f4843fb7ad76ba",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-l-body7-halpe26-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-734182ce_20230605",
        is_nested=True,
        size_bytes=105440684,
        sha256="03a66ae0aba2130723f96ab30542226e2a48782bd121ff1d8948bd50252e14c2",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-x-body7-halpe26-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606",
        is_nested=True,
        size_bytes=186431237,
        sha256="0c33d9ba030e7011686e6a7f48fd85df383378216f2f5765ae389c1828685e68",
        datasets=_HALPE26,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmw-m-s-cocktail14-256x192",
        project=OpenMmlabProject.RTMW,
        archive="rtmw-dw-m-s_simcc-cocktail14_270e-256x192_20231122",
        is_nested=False,
        size_bytes=58100176,
        sha256="a5c2bcd897a654e99df2e04e2a24724aea79f668d4d2a44f9146063ddccc27a3",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    OpenMmlabOnnxArchive(
        name="rtmw-x-l-cocktail14-256x192",
        project=OpenMmlabProject.RTMW,
        archive="rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122",
        is_nested=False,
        size_bytes=212739469,
        sha256="1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    OpenMmlabOnnxArchive(
        name="rtmw-x-l-cocktail14-384x288",
        project=OpenMmlabProject.RTMW,
        archive="rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122",
        is_nested=False,
        size_bytes=213433855,
        sha256="a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd",
        datasets=_COCKTAIL14,
        origin=_RTMW,
    ),
    OpenMmlabOnnxArchive(
        name="dwpose-t-ucoco-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-t_simcc-ucoco_dw-ucoco_270e-256x192-dcf277bf_20230728",
        is_nested=True,
        size_bytes=20678381,
        sha256="c7ea887c39daf391aad84d7b62a8f66ecdd8ac76a313688006159544bb45a978",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="dwpose-s-ucoco-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-s_simcc-ucoco_dw-ucoco_270e-256x192-3fd922c8_20230728",
        is_nested=True,
        size_bytes=31357652,
        sha256="4608671d47b7693a55601cbac109cbdd612553d7864666292b955c62e14ad66a",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="dwpose-m-ucoco-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728",
        is_nested=True,
        size_bytes=66976066,
        sha256="a4e4d56e9dc043e2171c73f5918f334509a47fde60182c1961370c7160334ac0",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="dwpose-l-ucoco-256x192",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-ucoco_dw-ucoco_270e-256x192-4d6dfc62_20230728",
        is_nested=True,
        size_bytes=124834650,
        sha256="aac5bed5adac364cee69e067c5272643c1a881e9e8890572c9ace24fb50c13da",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="dwpose-l-ucoco-384x288",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-l_simcc-ucoco_dw-ucoco_270e-384x288-2438fd99_20230728",
        is_nested=True,
        size_bytes=125375567,
        sha256="b06f1bc598ddbdb5008a61f4a411aa11ed331370b4f7f438126d6d99e168d147",
        datasets=_UCOCO,
        origin=_DWPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmpose-m-hand5-256x256",
        project=OpenMmlabProject.RTMPOSE_V1,
        archive="rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320",
        is_nested=True,
        size_bytes=51270352,
        sha256="45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d",
        datasets=_HAND5,
        origin=_RTMPOSE,
    ),
    OpenMmlabOnnxArchive(
        name="rtmo-t-body7-416x416",
        project=OpenMmlabProject.RTMO,
        archive="rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219",
        is_nested=False,
        size_bytes=25248869,
        sha256="6c71dea1d9d948917f2c562d58c881e4a11d7c8ce335d2920bcaa73d75e7c898",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    OpenMmlabOnnxArchive(
        name="rtmo-s-body7-640x640",
        project=OpenMmlabProject.RTMO,
        archive="rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211",
        is_nested=False,
        size_bytes=36442532,
        sha256="3da7ad88b209f9da8be87ba5c325610639af04de3b5c8a96649b98cd9e2848a2",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    OpenMmlabOnnxArchive(
        name="rtmo-m-body7-640x640",
        project=OpenMmlabProject.RTMO,
        archive="rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211",
        is_nested=False,
        size_bytes=82659451,
        sha256="6b9d3be1323cc030444f731bbe593ea61f59b9481e23da2f8b60cb4b72136e16",
        datasets=_BODY7,
        origin=_RTMO,
    ),
    OpenMmlabOnnxArchive(
        name="rtmo-l-body7-640x640",
        project=OpenMmlabProject.RTMO,
        archive="rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211",
        is_nested=False,
        size_bytes=163241029,
        sha256="17b361174d759d974879f9fb46d564ae658d004bfa070e6f1c9ad275d3fd6b87",
        datasets=_BODY7,
        origin=_RTMO,
    ),
)
"""Every OpenMMLab ONNX archive of the catalog."""

OPENMMLAB_WEIGHTS: tuple[ModelWeights, ...] = tuple(archive.to_weights() for archive in OPENMMLAB_ARCHIVES)
"""Every OpenMMLab ONNX graph of the catalog."""
