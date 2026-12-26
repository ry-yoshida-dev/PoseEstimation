import json
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from importlib.resources import files
from pathlib import Path

import pytest
from dictconfig_handler import DictConfigHandler
from inference_engine import OnnxAccelerator, OnnxRuntimeOptions, RuntimeKind
from license_kit import IntendedUse, LicenseCombination, Permission, UseAssessment, UsePolicy
from model_downloader import ModelWeights
from omegaconf import DictConfig, OmegaConf

from pose_estimation import StandardLayout
from pose_estimation.cropping import CropAlignment
from pose_estimation.models.bottom_up import BottomUpMethod, BottomUpSettings, RtmoParameters
from pose_estimation.models.lifting import LifterMethod, LifterSettings, MotionBertParameters
from pose_estimation.models.top_down import (
    RtmPoseParameters,
    TopDownMethod,
    TopDownSettings,
    VitPoseExpert,
    VitPoseParameters,
)
from pose_estimation.pose_config import PoseConfig
from pose_estimation.presets import BOTTOM_UP_PRESETS, LIFTER_PRESETS, TOP_DOWN_PRESETS
from pose_estimation.visualization import (
    ColorMode,
    PoseStyle,
    PoseStyleConfig,
    PoseVisualizer,
    PoseVisualizerConfig,
)
from pose_estimation.weights import POSE_WEIGHTS

_CONFIG: Path = Path(str(files("pose_estimation") / "config"))
_TOP_DOWN: list[tuple[TopDownMethod, str]] = [
    (method, name) for method in TopDownMethod for name in TOP_DOWN_PRESETS.names(method)
]
_BOTTOM_UP: list[tuple[BottomUpMethod, str]] = [
    (method, name) for method in BottomUpMethod for name in BOTTOM_UP_PRESETS.names(method)
]
_LIFTER: list[tuple[LifterMethod, str]] = [
    (method, name) for method in LifterMethod for name in LIFTER_PRESETS.names(method)
]
_PRESETS: list[tuple[str, str, str]] = [
    *(("top_down", method.value, name) for method, name in _TOP_DOWN),
    *(("bottom_up", method.value, name) for method, name in _BOTTOM_UP),
    *(("lifting", method.value, name) for method, name in _LIFTER),
]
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


def _loaded(group: str, method: str, name: str) -> DictConfig:
    loaded: object = OmegaConf.load(_CONFIG / group / method / f"{name}.yaml")
    assert isinstance(loaded, DictConfig)
    return loaded


def _handler(group: str, method: str, name: str) -> DictConfigHandler:
    return DictConfigHandler(cfg=_loaded(group, method, name))


def _enum_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"{type(value).__name__} is not written to YAML.")


def _plain(value: object) -> object:
    # The YAML form of a dataclass: Enums by value, nested dataclasses as mappings.
    written: object = json.loads(json.dumps(value, default=_enum_value))
    return written


def test_every_catalog_weight_has_exactly_one_preset() -> None:
    weights: list[str] = [
        *(TOP_DOWN_PRESETS.load(method, name).weights for method, name in _TOP_DOWN),
        *(BOTTOM_UP_PRESETS.load(method, name).weights for method, name in _BOTTOM_UP),
        *(LIFTER_PRESETS.load(method, name).weights for method, name in _LIFTER),
    ]
    assert sorted(weights) == sorted(POSE_WEIGHTS.names)


@pytest.mark.parametrize(("method", "name"), _TOP_DOWN, ids=str)
def test_top_down_presets_build_through_dictconfig_handler(method: TopDownMethod, name: str) -> None:
    settings: TopDownSettings = _handler("top_down", method.value, name).build_dataclass(
        TopDownSettings, key="top_down"
    )
    assert settings == TOP_DOWN_PRESETS.load(method, name)
    assert settings.method is method
    assert settings.is_flip_test
    # Every preset crops with the alignment its weights were trained with.
    assert settings.cropping.alignment is method.trained_alignment
    parameters: object = settings.method_parameters
    match method:
        case TopDownMethod.VITPOSE:
            assert isinstance(parameters, VitPoseParameters)
            assert parameters.expert is VitPoseExpert.COCO
            assert settings.input_width == 192 and settings.input_height == 256
        case TopDownMethod.RTMW | TopDownMethod.DWPOSE:
            assert isinstance(parameters, RtmPoseParameters)
            assert settings.layout is StandardLayout.COCO_WHOLEBODY_133
        case TopDownMethod.RTMPOSE:
            assert isinstance(parameters, RtmPoseParameters)
            assert settings.layout in {StandardLayout.COCO_17, StandardLayout.HALPE_26, StandardLayout.HAND_21}


@pytest.mark.parametrize(("method", "name"), _BOTTOM_UP, ids=str)
def test_bottom_up_presets_build_through_dictconfig_handler(method: BottomUpMethod, name: str) -> None:
    settings: BottomUpSettings = _handler("bottom_up", method.value, name).build_dataclass(
        BottomUpSettings, key="bottom_up"
    )
    assert settings == BOTTOM_UP_PRESETS.load(method, name)
    assert settings.input_width % 32 == 0
    parameters: object = settings.method_parameters
    assert isinstance(parameters, RtmoParameters)
    # The presets leave the graph's suppression threshold to its one owner, the RtmoParameters default.
    assert parameters.nms_score_threshold == RtmoParameters().nms_score_threshold


@pytest.mark.parametrize(("method", "name"), _LIFTER, ids=str)
def test_lifter_presets_build_through_dictconfig_handler(method: LifterMethod, name: str) -> None:
    settings: LifterSettings = _handler("lifting", method.value, name).build_dataclass(LifterSettings, key="lifter")
    assert settings == LIFTER_PRESETS.load(method, name)
    assert isinstance(settings.method_parameters, MotionBertParameters)


@pytest.mark.parametrize(("group", "method", "name"), _PRESETS, ids=str)
def test_presets_write_every_parameter_and_the_default_onnx_runtime(group: str, method: str, name: str) -> None:
    # RTMO's nms_score_threshold is a property of the exported graph, held by the RtmoParameters default alone.
    section: object = _loaded(group, method, name)[_SECTIONS[group]]
    assert isinstance(section, DictConfig)
    # ONNX Runtime options are written out at their defaults, so a preset shows every knob it can override.
    written: object = OmegaConf.to_container(section.onnx_runtime, resolve=True)
    assert written == _plain(asdict(OnnxRuntimeOptions()))
    parameters: object = section.parameters
    assert isinstance(parameters, DictConfig)
    settings: TopDownSettings | BottomUpSettings | LifterSettings
    match group:
        case "top_down":
            settings = TOP_DOWN_PRESETS.load(TopDownMethod(method), name)
        case "bottom_up":
            settings = BOTTOM_UP_PRESETS.load(BottomUpMethod(method), name)
        case _:
            settings = LIFTER_PRESETS.load(LifterMethod(method), name)
    assert settings.onnx_runtime == OnnxRuntimeOptions()
    built: object = settings.method_parameters
    assert is_dataclass(built)
    omitted: set[str] = {"nms_score_threshold"} if group == "bottom_up" else set()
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


def test_preset_catalog_rejects_unknown_presets_and_files(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        TOP_DOWN_PRESETS.load(TopDownMethod.RTMPOSE, "missing")
    with pytest.raises(FileNotFoundError):
        TOP_DOWN_PRESETS.load_file(tmp_path / "missing.yaml")
    with pytest.raises(KeyError):
        TOP_DOWN_PRESETS.parse("bottom_up: {}", source="text")
    with pytest.raises(TypeError):
        TOP_DOWN_PRESETS.parse("- 1", source="text")
    copied: Path = tmp_path / "copy.yaml"
    copied.write_text(
        (_CONFIG / "bottom_up" / "rtmo" / "s_body7_640x640.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert BOTTOM_UP_PRESETS.load_file(copied) == BOTTOM_UP_PRESETS.load(BottomUpMethod.RTMO, "s_body7_640x640")


def _composed(**sections: object) -> DictConfig:
    created: object = OmegaConf.create(sections)
    assert isinstance(created, DictConfig)
    return created


def _section(group: str, method: str, name: str) -> object:
    return _loaded(group, method, name)[_SECTIONS[group]]


def test_pose_config_builds_every_present_section() -> None:
    cfg: DictConfig = _composed(
        top_down=_section("top_down", "rtmpose", "m_body7_256x192"),
        lifter=_section("lifting", "motionbert", "h36m"),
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
    )
    config: PoseConfig = PoseConfig.from_config(cfg)
    assert config.top_down == TOP_DOWN_PRESETS.load(TopDownMethod.RTMPOSE, "m_body7_256x192")
    assert config.lifter == LIFTER_PRESETS.load(LifterMethod.MOTIONBERT, "h36m")
    assert config.bottom_up is None
    assert config.model_downloader.hub_settings.is_offline
    assert isinstance(config.model_downloader.use_policy, UsePolicy)
    assert config.model_downloader.use_policy.intended_use.is_research_only
    visualizer: PoseVisualizer = config.build_visualizer()
    assert visualizer.style.color_mode is ColorMode.BY_INSTANCE


def test_pose_config_without_optional_sections() -> None:
    config: PoseConfig = PoseConfig.from_config(_composed(bottom_up=_section("bottom_up", "rtmo", "s_body7_640x640")))
    assert config.model_downloader.use_policy is None
    assert not config.model_downloader.hub_settings.is_offline
    assert config.visualizer is None
    with pytest.raises(ValueError, match="visualizer"):
        config.build_visualizer()
    with pytest.raises(ValueError, match="section"):
        PoseConfig.from_config(_composed(model_downloader={}))
    keyed: PoseConfig = PoseConfig.from_config(
        _composed(models={"person": _section("top_down", "vitpose", "base_simple")}), top_down_key="models.person"
    )
    assert keyed.top_down is not None


def test_visualizer_config_defaults_match_the_python_defaults() -> None:
    built: PoseStyle = PoseStyleConfig().to_style()
    default: PoseStyle = PoseStyle()
    for field in fields(PoseStyle):
        if field.name == "readable_text_color":
            continue
        assert getattr(built, field.name) == getattr(default, field.name), field.name
    assert built.readable_text_color.dark.to_rgb_int == default.readable_text_color.dark.to_rgb_int
    assert built.readable_text_color.light.to_rgb_int == default.readable_text_color.light.to_rgb_int
    assert isinstance(PoseVisualizerConfig().build(), PoseVisualizer)


def test_visualizer_config_builds_nested_sections() -> None:
    cfg: DictConfig = _composed(
        visualizer={
            "style": {
                "part_scales": {"hands": 0.5},
                "line_width": {"ratio": 0.02, "minimum": 1.0, "maximum": 30.0},
                "outline_color": None,
                "box_color": "#ffffff",
                "label_placement": {"ranks": {"above_right": None}, "avoidance": "greedy"},
            },
            "drawer": {"backend": "opencv"},
        }
    )
    config: PoseVisualizerConfig = DictConfigHandler(cfg=cfg).build_dataclass(PoseVisualizerConfig, key="visualizer")
    style: PoseStyle = config.style.to_style()
    assert [(scale.part.value, scale.scale) for scale in style.part_scales] == [("hands", 0.5)]
    assert style.outline_color is None
    assert style.line_width.maximum == 30.0
    assert style.label_placement.ranks.above_right is None
    with pytest.raises(ValueError):
        PoseStyleConfig(left_color="red")
    with pytest.raises(ValueError):
        PoseStyleConfig(part_scales={"tail": 1.0})


def test_command_line_overrides_reach_the_parameters_and_the_onnx_runtime() -> None:
    cfg: DictConfig = _composed(top_down=_section("top_down", "rtmpose", "m_body7_256x192"))
    overrides: DictConfig = OmegaConf.from_dotlist(
        ["top_down.parameters.simcc_score_rule=mean", "top_down.onnx_runtime.accelerator=cpu"]
    )
    merged: object = OmegaConf.merge(cfg, overrides)
    assert isinstance(merged, DictConfig)
    config: PoseConfig = PoseConfig.from_config(merged)
    assert config.top_down is not None
    assert config.top_down.onnx_runtime.accelerator is OnnxAccelerator.CPU
    parameters: object = config.top_down.method_parameters
    assert isinstance(parameters, RtmPoseParameters)
    assert parameters.simcc_score_rule.value == "mean"


def test_method_parameters_take_defaults_and_compare_by_their_built_values() -> None:
    omitted: TopDownSettings = TopDownSettings(
        method=TopDownMethod.RTMPOSE,
        runtime=RuntimeKind.ONNX,
        weights="rtmpose-m-body7-256x192",
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    written: TopDownSettings = TopDownSettings(
        method=TopDownMethod.RTMPOSE,
        runtime=RuntimeKind.ONNX,
        parameters={"simcc_split_ratio": 2.0},
        weights="rtmpose-m-body7-256x192",
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    assert omitted.method_parameters == RtmPoseParameters()
    assert omitted == written
    assert hash(omitted.method_parameters) == hash(written.method_parameters)
    changed: TopDownSettings = TopDownSettings(
        method=TopDownMethod.RTMPOSE,
        runtime=RuntimeKind.ONNX,
        parameters={"simcc_split_ratio": 3.0},
        weights="rtmpose-m-body7-256x192",
        layout=StandardLayout.COCO_17,
        input_width=192,
        input_height=256,
    )
    assert omitted != changed


def test_method_parameters_reject_fields_of_other_methods() -> None:
    with pytest.raises((TypeError, ValueError, KeyError)):
        TopDownSettings(
            method=TopDownMethod.RTMPOSE,
            runtime=RuntimeKind.ONNX,
            parameters={"expert": "coco"},
            weights="rtmpose-m-body7-256x192",
            layout=StandardLayout.COCO_17,
            input_width=192,
            input_height=256,
        )


def test_vitpose_expert_must_predict_the_layout() -> None:
    assert VitPoseExpert.COCO.layout is StandardLayout.COCO_17
    with pytest.raises(ValueError, match="expert"):
        TopDownSettings(
            method=TopDownMethod.VITPOSE,
            parameters={"expert": "coco"},
            weights="vitpose-base-simple",
            layout=StandardLayout.HALPE_26,
            input_width=192,
            input_height=256,
        )


def test_rtmo_thresholds_respect_the_graph_nms_threshold() -> None:
    with pytest.raises(ValueError, match="nms"):
        RtmoParameters(score_threshold=0.01)
    with pytest.raises(ValueError, match="nms"):
        BottomUpSettings(weights="rtmo-s-body7-640x640", parameters={"nms_score_threshold": 0.2})
    local: BottomUpSettings = BottomUpSettings(
        weights="exported/rtmo.onnx",
        runtime=RuntimeKind.ONNX,
        parameters={"score_threshold": 0.3, "nms_score_threshold": 0.25},
    )
    assert isinstance(local.method_parameters, RtmoParameters)
    assert local.method_parameters.nms_score_threshold == 0.25


def test_trained_alignment_follows_the_method() -> None:
    assert TopDownMethod.VITPOSE.trained_alignment is CropAlignment.UNBIASED
    assert all(
        method.trained_alignment is CropAlignment.STANDARD
        for method in (TopDownMethod.RTMPOSE, TopDownMethod.RTMW, TopDownMethod.DWPOSE)
    )
