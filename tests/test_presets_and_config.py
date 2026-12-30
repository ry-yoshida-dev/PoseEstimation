import json
from dataclasses import asdict, fields, is_dataclass, replace
from enum import Enum
from importlib.resources import files
from pathlib import Path

import pytest
from color.container import Hex
from dictconfig_handler import DictConfigHandler
from image_tools import CropAlignment
from inference_engine import OnnxAccelerator, OnnxRuntimeOptions, RuntimeSettings
from license_kit import IntendedUse, LicenseCombination, Permission, UseAssessment, UsePolicy
from model_downloader import ModelWeights, WeightsSettings
from omegaconf import DictConfig, OmegaConf

from pose_estimation import BodyProportions, SpatialPoseReconstructor, StandardLayout
from pose_estimation.configuration import PoseConfig
from pose_estimation.models.bottom_up import BottomUpSettings, RtmoParameters
from pose_estimation.models.lifting import LifterSettings
from pose_estimation.models.top_down import (
    RtmPoseParameters,
    Rtmw3dParameters,
    TopDownBackend,
    TopDownLoader,
    TopDownSettings,
    VitPoseExpert,
    VitPoseParameters,
)
from pose_estimation.presets import BOTTOM_UP_PRESETS, LIFTER_PRESETS, TOP_DOWN_PRESETS
from pose_estimation.visualization import (
    ColorMode,
    PartScales,
    PoseStyle,
    PoseVisualizer,
    PoseVisualizerConfig,
    SidePalette,
    SpatialPoseVisualizer,
)
from pose_estimation.weights import POSE_WEIGHTS

_CONFIG: Path = Path(str(files("pose_estimation") / "config"))
_PRESETS: tuple[str, ...] = (*TOP_DOWN_PRESETS.names(), *BOTTOM_UP_PRESETS.names(), *LIFTER_PRESETS.names())
_SECTIONS: dict[str, str] = {"top_down": "top_down", "bottom_up": "bottom_up", "lifting": "lifter"}
_COMMERCIAL: IntendedUse = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=True,
)


def _loaded(name: str) -> DictConfig:
    loaded: object = OmegaConf.load(_CONFIG / f"{name}.yaml")
    assert isinstance(loaded, DictConfig)
    return loaded


def _section(name: str) -> DictConfig:
    section: object = _loaded(name)[_SECTIONS[name.partition("/")[0]]]
    assert isinstance(section, DictConfig)
    return section


def _enum_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"{type(value).__name__} is not written to YAML.")


def _plain(value: object) -> object:
    # The YAML form of a dataclass: Enums by value, nested dataclasses as mappings.
    written: object = json.loads(json.dumps(value, default=_enum_value))
    return written


def _settings(name: str) -> TopDownSettings | BottomUpSettings | LifterSettings:
    match name.partition("/")[0]:
        case "top_down":
            return TOP_DOWN_PRESETS.load(name)
        case "bottom_up":
            return BOTTOM_UP_PRESETS.load(name)
        case _:
            return LIFTER_PRESETS.load(name)


def test_every_catalog_weight_has_exactly_one_preset() -> None:
    assert sorted(_settings(name).weights.name for name in _PRESETS) == sorted(POSE_WEIGHTS.names)


@pytest.mark.parametrize("name", TOP_DOWN_PRESETS.names())
def test_presets_lie_in_the_folder_of_their_backend(name: str) -> None:
    assert TOP_DOWN_PRESETS.load(name).backend.value == name.split("/")[1]


@pytest.mark.parametrize("name", TOP_DOWN_PRESETS.names())
def test_top_down_presets_match_the_training_of_their_weights(name: str) -> None:
    settings: TopDownSettings = TOP_DOWN_PRESETS.load(name)
    # mmpose evaluates RTMW3D without the flip test.
    assert settings.is_flip_test is (settings.backend is not TopDownBackend.RTMW3D)
    parameters: object = settings.backend_parameters
    match settings.backend:
        case TopDownBackend.VITPOSE:
            assert isinstance(parameters, VitPoseParameters)
            assert parameters.input_alignment is CropAlignment.UNBIASED
            assert parameters.expert is VitPoseExpert.COCO
            assert settings.input_width == 192 and settings.input_height == 256
        case TopDownBackend.RTMPOSE:
            assert isinstance(parameters, RtmPoseParameters)
            assert parameters.input_alignment is CropAlignment.STANDARD
            is_whole_body: bool = settings.weights.name.startswith(("rtmw", "dwpose"))
            assert (settings.layout is StandardLayout.COCO_WHOLEBODY_133) is is_whole_body
        case TopDownBackend.RTMW3D:
            assert isinstance(parameters, Rtmw3dParameters)
            assert parameters.input_alignment is CropAlignment.STANDARD
            assert settings.layout is StandardLayout.COCO_WHOLEBODY_133
            assert parameters.depth_bin_count == 576


@pytest.mark.parametrize("name", BOTTOM_UP_PRESETS.names())
def test_bottom_up_presets_leave_the_suppression_threshold_to_its_owner(name: str) -> None:
    settings: BottomUpSettings = BOTTOM_UP_PRESETS.load(name)
    assert settings.input_width % 32 == 0
    assert settings.parameters.nms_score_threshold == RtmoParameters().nms_score_threshold


@pytest.mark.parametrize("name", _PRESETS)
def test_presets_write_every_parameter_and_runtime_setting(name: str) -> None:
    section: DictConfig = _section(name)
    settings: TopDownSettings | BottomUpSettings | LifterSettings = _settings(name)
    # ONNX Runtime options are written out at their defaults, so a preset shows every knob it can override.
    written: object = OmegaConf.to_container(section.execution, resolve=True)
    assert written == _plain(asdict(settings.execution))
    assert settings.execution.onnx_runtime == OnnxRuntimeOptions()
    parameters: object = section.parameters
    assert isinstance(parameters, DictConfig)
    built: object = settings.backend_parameters if isinstance(settings, TopDownSettings) else settings.parameters
    assert is_dataclass(built)
    # RTMO's nms_score_threshold is a property of the exported model, held by the RtmoParameters default alone.
    omitted: set[str] = {"nms_score_threshold"} if isinstance(built, RtmoParameters) else set()
    assert {str(key) for key in parameters.keys()} == {field.name for field in fields(built)} - omitted


@pytest.mark.parametrize("name", POSE_WEIGHTS.names)
def test_catalog_weights_declare_licensing_and_origin(name: str) -> None:
    weights: ModelWeights = POSE_WEIGHTS.get(name)
    assert weights.training_datasets
    assert isinstance(weights.license, LicenseCombination)
    assert weights.origin is not None
    commercial: UseAssessment = UseAssessment.of(weights.license, _COMMERCIAL)
    if name.startswith("vitpose"):
        # MAE pre-training weights are CC BY-NC 4.0, and every ViTPose backbone starts from them.
        assert commercial.permission is Permission.PROHIBITED
    elif name.startswith("motionbert"):
        # AMASS forbids commercial use of models trained on it.
        assert commercial.permission is Permission.PROHIBITED
    elif name.startswith("rtmw"):
        # Cocktail14 includes 300W, whose images may not be used commercially.
        assert commercial.permission is Permission.PROHIBITED
    else:
        assert commercial.permission is not Permission.PROHIBITED


def test_catalogs_load_only_their_own_presets_and_files(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="m_body7_256x192"):
        TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x129")
    with pytest.raises(KeyError):
        TOP_DOWN_PRESETS.load("bottom_up/rtmo/s_body7_640x640")
    copied: Path = tmp_path / "copy.yaml"
    copied.write_text((_CONFIG / "bottom_up/rtmo/s_body7_640x640.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert BOTTOM_UP_PRESETS.load_file(copied) == BOTTOM_UP_PRESETS.load("bottom_up/rtmo/s_body7_640x640")


def _composed(**sections: object) -> DictConfig:
    created: object = OmegaConf.create(sections)
    assert isinstance(created, DictConfig)
    return created


def test_pose_config_builds_every_present_section() -> None:
    cfg: DictConfig = _composed(
        top_down=_section("top_down/rtmpose/m_body7_256x192"),
        lifter=_section("lifting/motionbert/h36m"),
        model_downloader={"hub_settings": {"is_offline": True}},
        use_policy={
            "intended_use": {
                "is_commercial": False,
                "is_research_only": True,
                "is_used_for_ai_training": False,
                "is_modified": False,
                "is_combined": False,
                "is_redistributed": False,
                "is_offered_over_network": False,
            }
        },
        visualizer={"style": {"color_mode": "by_instance", "palette": {"preset": "okabe_ito"}}},
        reconstructor={"body": {"stature": 1.8}, "minimum_score": 0.5},
        spatial_visualizer={
            "view": {"azimuth_degrees": 90.0, "background_color": {"value": "#ffffff"}},
            "style": {"color_mode": "by_side"},
            "drawer": {"backend": "opencv"},
        },
    )
    config: PoseConfig = PoseConfig.from_config(cfg)
    assert config.top_down == TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x192")
    assert config.lifter == LIFTER_PRESETS.load("lifting/motionbert/h36m")
    assert config.bottom_up is None
    assert config.model_downloader.hub_settings.is_offline
    assert isinstance(config.model_downloader.use_policy, UsePolicy)
    assert config.model_downloader.use_policy.intended_use.is_research_only
    visualizer: PoseVisualizer = config.build_visualizer()
    assert visualizer.style.color_mode is ColorMode.BY_INSTANCE
    assert config.reconstructor == SpatialPoseReconstructor(body=BodyProportions(stature=1.8), minimum_score=0.5)
    spatial_visualizer: SpatialPoseVisualizer | None = config.spatial_visualizer
    assert spatial_visualizer is not None
    assert spatial_visualizer.view.azimuth_degrees == 90.0
    assert spatial_visualizer.view.background_color == Hex(value="#ffffff")
    assert spatial_visualizer.view.width == 800


def test_pose_config_without_optional_sections() -> None:
    config: PoseConfig = PoseConfig.from_config(_composed(bottom_up=_section("bottom_up/rtmo/s_body7_640x640")))
    assert config.model_downloader.use_policy is None
    assert not config.model_downloader.hub_settings.is_offline
    assert config.visualizer is None
    assert config.spatial_visualizer is None
    assert config.reconstructor == SpatialPoseReconstructor()
    with pytest.raises(ValueError, match="visualizer"):
        config.build_visualizer()
    with pytest.raises(ValueError, match="section"):
        PoseConfig.from_config(_composed(model_downloader={}))
    keyed: PoseConfig = PoseConfig.from_config(
        _composed(models={"person": _section("top_down/vitpose/base_simple")}), top_down_key="models.person"
    )
    assert keyed.top_down is not None


def test_visualizer_config_builds_nested_sections() -> None:
    cfg: DictConfig = _composed(
        visualizer={
            "style": {
                "part_scales": {"hands": 0.5},
                "side_palette": {"left": {"value": "#112233"}},
                "confidence_palette": {"colors": [{"value": "#000000"}, {"value": "#ffffff"}], "high_score": 0.8},
                "line_width": {"ratio": 0.02, "minimum": 1.0, "maximum": 30.0},
                "outline_opacity": 0.0,
                "is_box_color_fixed": True,
                "box_color": {"value": "#ffffff"},
                "image_reference_share": 0.5,
                "label_placement": {"ranks": {"above_right": None}, "avoidance": "greedy"},
            },
            "drawer": {"backend": "opencv"},
        }
    )
    config: PoseVisualizerConfig = DictConfigHandler(cfg=cfg).build_dataclass(PoseVisualizerConfig, key="visualizer")
    style: PoseStyle = config.style
    assert style.part_scales == PartScales(hands=0.5)
    assert style.side_palette == SidePalette(left=Hex(value="#112233"))
    assert len(style.confidence_palette.colors) == 2
    assert style.confidence_palette.high_score == 0.8
    assert style.outline_opacity == 0.0
    assert style.box_color == Hex(value="#ffffff")
    assert style.image_reference_share == 0.5
    assert style.line_width.maximum == 30.0
    assert style.label_placement.ranks.above_right is None
    assert config.build().style is style


@pytest.mark.parametrize("style", [{"part_scales": {"tail": 1.0}}, {"outline_color": {"value": "red"}}], ids=str)
def test_visualizer_config_rejects_unknown_parts_and_colors(style: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        DictConfigHandler(cfg=_composed(visualizer={"style": style})).build_dataclass(
            PoseVisualizerConfig, key="visualizer"
        )


def test_command_line_overrides_reach_the_parameters_and_the_onnx_runtime() -> None:
    cfg: DictConfig = _composed(top_down=_section("top_down/rtmpose/m_body7_256x192"))
    overrides: DictConfig = OmegaConf.from_dotlist(
        ["top_down.parameters.simcc_score_rule=mean", "top_down.execution.onnx_runtime.accelerator=cpu"]
    )
    merged: object = OmegaConf.merge(cfg, overrides)
    assert isinstance(merged, DictConfig)
    config: PoseConfig = PoseConfig.from_config(merged)
    assert config.top_down is not None
    assert config.top_down.execution.onnx_runtime.accelerator is OnnxAccelerator.CPU
    parameters: object = config.top_down.backend_parameters
    assert isinstance(parameters, RtmPoseParameters)
    assert parameters.simcc_score_rule.value == "mean"


def test_backend_parameters_take_defaults_and_compare_by_their_built_values() -> None:
    omitted: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        weights=WeightsSettings(name="rtmpose-m-body7-256x192"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    written: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        parameters={"simcc_split_ratio": 2.0},
        weights=WeightsSettings(name="rtmpose-m-body7-256x192"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    assert omitted.backend_parameters == RtmPoseParameters()
    assert omitted == written
    assert hash(omitted.backend_parameters) == hash(written.backend_parameters)
    changed: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        parameters={"simcc_split_ratio": 3.0},
        weights=WeightsSettings(name="rtmpose-m-body7-256x192"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    assert omitted != changed


def test_backend_parameters_reject_fields_of_other_backends() -> None:
    with pytest.raises((TypeError, ValueError, KeyError)):
        TopDownSettings(
            backend=TopDownBackend.RTMPOSE,
            parameters={"expert": "coco"},
            weights=WeightsSettings(name="rtmpose-m-body7-256x192"),
            layout=StandardLayout.COCO_17,
            input_width=192,
            input_height=256,
        )


def test_vitpose_expert_must_predict_the_layout() -> None:
    assert VitPoseExpert.COCO.layout is StandardLayout.COCO_17
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        parameters={"expert": "coco"},
        weights=WeightsSettings(name="vitpose-base-simple"),
        layout=StandardLayout.HALPE_26,
        input_width=192,
        input_height=256,
    )
    with pytest.raises(ValueError, match="expert"):
        TopDownLoader.load(settings)


def test_rtmo_thresholds_respect_the_nms_threshold_of_the_model() -> None:
    with pytest.raises(ValueError, match="nms"):
        RtmoParameters(score_threshold=0.01)
    with pytest.raises(ValueError, match="nms"):
        DictConfigHandler(
            cfg=_composed(
                bottom_up={"weights": {"name": "exported/rtmo.onnx"}, "parameters": {"nms_score_threshold": 0.2}}
            )
        ).build_dataclass(BottomUpSettings, key="bottom_up")
    assert RtmoParameters(score_threshold=0.3, nms_score_threshold=0.25).nms_score_threshold == 0.25


def test_the_flip_test_needs_a_batch_for_both_images() -> None:
    settings: TopDownSettings = TOP_DOWN_PRESETS.load("top_down/rtmpose/m_body7_256x192")
    with pytest.raises(ValueError, match="batch_size"):
        replace(settings, execution=RuntimeSettings(batch_size=1))


@pytest.mark.parametrize("value", [-1.0, 256.0, float("nan"), float("inf")])
def test_the_letterbox_fill_is_a_pixel_value(value: float) -> None:
    with pytest.raises(ValueError, match="fill_value"):
        RtmoParameters(fill_value=value)


def test_settings_do_not_follow_later_changes_of_the_given_parameters() -> None:
    parameters: dict[str, object | None] = {"simcc_split_ratio": 2.0}
    settings: TopDownSettings = TopDownSettings(
        backend=TopDownBackend.RTMPOSE,
        parameters=parameters,
        weights=WeightsSettings(name="local.onnx"),
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    parameters["simcc_split_ratio"] = 3.0
    assert replace(settings, is_flip_test=True).backend_parameters == settings.backend_parameters
