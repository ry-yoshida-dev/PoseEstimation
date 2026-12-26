import pytest
import torch

from pose_estimation.tensors import CoordinateDtype, DeviceConstant, HostUpload


def _devices() -> list[torch.device]:
    return [
        torch.device("cpu"),
        *([torch.device("cuda")] if torch.cuda.is_available() else []),
        *([torch.device("mps")] if torch.backends.mps.is_available() else []),
    ]


@pytest.mark.parametrize("device", _devices(), ids=str)
def test_host_upload_converts_on_the_host_and_keeps_tensors_in_place(device: torch.device) -> None:
    dtype: torch.dtype = CoordinateDtype.of(device)
    uploaded: torch.Tensor = HostUpload.tensor([[1.0, 2.0], [3.0, 4.0]], dtype, device)
    assert uploaded.device.type == device.type and uploaded.dtype == dtype
    torch.testing.assert_close(uploaded.cpu(), torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype))
    # float64 host tensors reach MPS as float32, converted before the transfer.
    moved: torch.Tensor = HostUpload.move(torch.arange(3, dtype=torch.float64), device, dtype)
    assert moved.device.type == device.type and moved.dtype == dtype
    assert HostUpload.move(uploaded, uploaded.device) is uploaded


@pytest.mark.parametrize("device", _devices(), ids=str)
def test_device_constant_uploads_once_per_device_and_dtype(device: torch.device) -> None:
    constant: DeviceConstant = DeviceConstant((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (1, 3, 2))
    first: torch.Tensor = constant.on(device, torch.float32)
    assert first.shape == (1, 3, 2) and first.dtype == torch.float32
    assert constant.on(device, torch.float32) is first
    assert constant.on(device, torch.int64).dtype == torch.int64
    torch.testing.assert_close(first.cpu().flatten(), torch.arange(1.0, 7.0))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=str)
def test_mps_uploads_hold_the_values_of_the_call(dtype: torch.dtype) -> None:
    # A non-blocking MPS copy reads the host memory after the call returned, by when the caller may have reused it.
    source: torch.Tensor = torch.ones((8, 3, 2160, 3840), dtype=dtype)
    uploaded: torch.Tensor = HostUpload.move(source, torch.device("mps"))
    source.fill_(7)
    assert int((uploaded != 1).sum().item()) == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_results_are_complete_when_moved_to_the_host() -> None:
    computed: torch.Tensor = torch.ones((8, 3, 2160, 3840), device="mps") * 3.0
    assert bool((HostUpload.move(computed, torch.device("cpu")) == 3.0).all())


def test_device_constant_rejects_a_shape_that_does_not_hold_the_values() -> None:
    with pytest.raises(ValueError, match="shape"):
        DeviceConstant((1.0, 2.0, 3.0), (2, 2))


def test_coordinate_dtype_falls_back_to_float32_only_on_mps() -> None:
    assert CoordinateDtype.of(torch.device("cpu")) == torch.float64
    assert CoordinateDtype.of(torch.device("mps")) == torch.float32
