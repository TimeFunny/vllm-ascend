# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    # Independent FP32 reductions can land on adjacent BF16 values.
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    return tolerance, tolerance


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_rms_norm_cast(dtype: torch.dtype, num_tokens: int):
    torch.manual_seed(7)
    hidden_size = 7168
    epsilon = 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu")
    gamma = torch.randn(hidden_size, dtype=dtype, device="npu")

    expected, _ = torch_npu.npu_rms_norm(x, gamma, epsilon)
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon, 0)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    # Routing must consume the widened, already-rounded RMSNorm result.
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rms_norm_cast_npu_graph(dtype: torch.dtype):
    torch.manual_seed(11)
    x = torch.randn(16, 7168, dtype=dtype, device="npu")
    gamma = torch.randn(7168, dtype=dtype, device="npu")
    expected, _ = torch_npu.npu_rms_norm(x, gamma, 1e-6)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(
        graph,
        capture_error_mode="thread_local",
        auto_dispatch_capture=True,
    ):
        actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(
            x,
            gamma,
            1e-6,
        )
    graph.replay()

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_fp32, actual.float(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [1, 16, 128])
def test_rms_norm_cast_cr_rsqrt(dtype: torch.dtype, num_tokens: int):
    # mode 1 uses a correctly-rounded scalar rsqrt; compare against an FP64
    # CPU reference for the whole norm chain.
    torch.manual_seed(23)
    hidden_size, epsilon = 7168, 1e-6
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device="npu")
    gamma = torch.randn(hidden_size, dtype=dtype, device="npu")
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(x, gamma, epsilon, 1)
    x32 = x.float().cpu().double()
    w32 = gamma.float().cpu().double()
    variance = x32.pow(2).mean(-1, keepdim=True)
    ref = (x32 * torch.rsqrt(variance + epsilon) * w32).to(dtype)
    # FP32 mode may differ by one ULP from the FP64 reference because the
    # final result is rounded to FP32; half/BF16 outputs are RNE stores.
    atol = 2e-6 if dtype == torch.float32 else 0
    torch.testing.assert_close(actual.cpu(), ref, rtol=0, atol=atol)
    torch.testing.assert_close(actual_fp32.cpu(), actual.float().cpu(), rtol=0, atol=0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="RmsNormCast is configured for Ascend A2/A3",
)
@pytest.mark.parametrize("hidden", [5120, 65536])
def test_rms_norm_cast_tiled_fp32(hidden: int):
    torch.manual_seed(31)
    x = torch.randn(2, hidden, dtype=torch.float32, device="npu")
    gamma = torch.randn(hidden, dtype=torch.float32, device="npu")
    actual, actual_fp32 = torch.ops._C_ascend.npu_rms_norm_cast(
        x, gamma, 1e-6, 1, 1)
    if hidden > 8192:
        # Stress path: only finite/output-shape assertions on CI hardware.
        assert torch.isfinite(actual).all()
        assert actual.shape == x.shape
        assert actual_fp32.dtype == torch.float32
    else:
        x64, w64 = x.double(), gamma.double()
        var = x64.pow(2).mean(-1, keepdim=True)
        ref = ((x64 * torch.rsqrt(var + 1e-6)) * w64).float()
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
