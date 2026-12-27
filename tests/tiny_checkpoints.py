"""Randomly initialized ViTPose and MotionBERT checkpoints, small enough to load and export within a test."""

from pathlib import Path

import safetensors.torch
import torch
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from transformers import VitPoseBackboneConfig, VitPoseConfig, VitPoseForPoseEstimation

from pose_estimation.models.lifting import LifterSettings, MotionBertArchitecture, MotionBertParameters
from pose_estimation.models.lifting.network import DSTformer
from pose_estimation.models.top_down import TopDownBackend, TopDownSettings, VitPoseExpert

INPUT_WIDTH: int = 48
INPUT_HEIGHT: int = 64
CLIP_LENGTH: int = 9


def vitpose_settings(directory: Path, expert: VitPoseExpert, expert_count: int) -> TopDownSettings:
    """Save a ViTPose checkpoint with ``expert_count`` experts and return settings loading it."""
    torch.manual_seed(0)
    config: VitPoseConfig = VitPoseConfig(
        backbone_config=VitPoseBackboneConfig(
            image_size=[INPUT_HEIGHT, INPUT_WIDTH],
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            mlp_ratio=2,
            num_experts=expert_count,
            part_features=4 if expert_count > 1 else 0,
        ),
    )
    config.num_labels = expert.layout.layout.size
    model: VitPoseForPoseEstimation = VitPoseForPoseEstimation(config)
    # The initialization of transformers is so small that the experts would hardly differ.
    for name, parameter in model.named_parameters():
        if ".experts." in name:
            torch.nn.init.normal_(parameter)
    safetensors.torch.save_file(model.state_dict(), directory / "model.safetensors")
    config.to_json_file(directory / "config.json", use_diff=False)
    return TopDownSettings(
        backend=TopDownBackend.VITPOSE,
        # Heatmaps of random weights have no peaks: DARK divides by curvatures near 0 and magnifies rounding errors.
        parameters={
            "config_path": str(directory / "config.json"),
            "expert": expert.value,
            "dark_kernel_size": None,
        },
        weights=WeightsSettings(name=str(directory / "model.safetensors")),
        layout=expert.layout,
        input_width=INPUT_WIDTH,
        input_height=INPUT_HEIGHT,
        is_flip_test=True,
        execution=RuntimeSettings(device=Device.CPU, batch_size=4),
    )


def motionbert_settings(directory: Path, is_root_relative: bool = True) -> LifterSettings:
    """Save a MotionBERT checkpoint for clips of ``CLIP_LENGTH`` frames and return settings loading it."""
    torch.manual_seed(0)
    architecture: MotionBertArchitecture = MotionBertArchitecture(
        dim_feat=16, dim_rep=16, depth=2, num_heads=2, max_length=CLIP_LENGTH
    )
    network: DSTformer = DSTformer(architecture)
    torch.nn.init.normal_(network.temp_embed)
    torch.nn.init.normal_(network.pos_embed)
    state: dict[str, torch.Tensor] = {f"module.{name}": value for name, value in network.state_dict().items()}
    torch.save({"model_pos": state}, directory / "best_epoch.bin")
    return LifterSettings(
        parameters=MotionBertParameters(
            architecture=architecture, clip_length=CLIP_LENGTH, is_root_relative=is_root_relative
        ),
        weights=WeightsSettings(name=str(directory / "best_epoch.bin")),
        execution=RuntimeSettings(device=Device.CPU, batch_size=4),
    )
