from pathlib import Path

import pytest
import torch
from model_downloader import ModelDownloader, WeightsSettings
from motionbert_reference import MotionBertReference

from pose_estimation.models.lifting import LifterLoader, LifterSettings, MotionBertArchitecture, MotionBertParameters
from pose_estimation.models.lifting.network import DSTformer

_SHAPE: dict[str, int] = {"dim_feat": 16, "dim_rep": 24, "depth": 2, "num_heads": 2, "max_length": 27}


def _pair(mlp_ratio: float) -> tuple[DSTformer, torch.nn.Module]:
    reference: torch.nn.Module = MotionBertReference.dstformer(mlp_ratio=mlp_ratio, **_SHAPE)
    port: DSTformer = DSTformer(MotionBertArchitecture(mlp_ratio=mlp_ratio, **_SHAPE))
    port.load_state_dict(reference.state_dict(), strict=True)
    return port.eval(), reference


@pytest.mark.parametrize("mlp_ratio", [2.0, 4.0])
@pytest.mark.parametrize("frames", [27, 10, 1])
def test_port_matches_motionbert(mlp_ratio: float, frames: int) -> None:
    port, reference = _pair(mlp_ratio)
    generator: torch.Generator = torch.Generator().manual_seed(frames)
    motion: torch.Tensor = torch.rand((3, frames, 17, 3), generator=generator) * 2.0 - 1.0
    with torch.no_grad():
        expected: torch.Tensor = reference(motion)
        actual: torch.Tensor = port(motion)
    assert actual.shape == (3, frames, 17, 3)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_state_names_match_motionbert_exactly() -> None:
    port, reference = _pair(2.0)
    assert sorted(port.state_dict()) == sorted(reference.state_dict())


def test_longer_sequences_are_rejected() -> None:
    port, _ = _pair(2.0)
    with pytest.raises(ValueError, match="at most 27 frames"):
        port(torch.zeros((1, 28, 17, 3)))


def _load(path: Path) -> DSTformer:
    parameters: MotionBertParameters = MotionBertParameters(
        architecture=MotionBertArchitecture(
            dim_feat=16, dim_rep=24, depth=2, num_heads=2, mlp_ratio=2.0, max_length=27
        ),
        clip_length=27,
    )
    return LifterLoader.load_network(
        LifterSettings(weights=WeightsSettings(name=str(path)), parameters=parameters), ModelDownloader()
    )


def test_checkpoints_saved_by_data_parallel_are_loaded(tmp_path: Path) -> None:
    port, reference = _pair(2.0)
    path: Path = tmp_path / "best_epoch.bin"
    state: dict[str, torch.Tensor] = {f"module.{name}": value for name, value in reference.state_dict().items()}
    torch.save({"epoch": 1, "model_pos": state}, path)
    loaded: dict[str, torch.Tensor] = _load(path).state_dict()
    expected: dict[str, torch.Tensor] = port.state_dict()
    assert loaded.keys() == expected.keys()
    assert all(torch.equal(loaded[name], value) for name, value in expected.items())


def test_checkpoint_without_model_pos_is_rejected(tmp_path: Path) -> None:
    path: Path = tmp_path / "checkpoint.bin"
    torch.save({"model": {}}, path)
    with pytest.raises(KeyError, match="model_pos"):
        _load(path)


@pytest.mark.parametrize(
    "content",
    [[1, 2], {"model_pos": [1]}, {"model_pos": {"weight": 1.0}}],
    ids=["not a mapping", "state not a mapping", "not tensors"],
)
def test_malformed_checkpoints_are_rejected(tmp_path: Path, content: object) -> None:
    path: Path = tmp_path / "checkpoint.bin"
    torch.save(content, path)
    with pytest.raises(TypeError):
        _load(path)
