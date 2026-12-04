"""Weight-only symmetric INT8 packing for the MoE direct scheduler."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def quantize_expert_weights(weights):
    """Pack floating [experts, input, output] weights with FP32 output scales.

    Weights must be finite. Packing is performed once, outside inference timing.
    """
    if (weights.ndim != 3 or not weights.is_cuda or not weights.numel()
            or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected nonempty floating CUDA expert weights")
    by_output = weights.transpose(-1, -2).float().contiguous()
    maximum = by_output.abs().amax(dim=-1)
    scales = torch.where(maximum > 0, (maximum / 127).clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    codes = (by_output / scales[..., None]).round().clamp(-127, 127).to(torch.int8)
    return codes.transpose(-1, -2), scales


@torch.no_grad()
def pack_int4_expert_weights(weights, group_size=64):
    """Pack signed symmetric INT4 codes along K, low nibble first, with bias 8."""
    if (weights.ndim != 3 or not weights.is_cuda or not weights.numel()
            or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or group_size not in (32, 64, 128)):
        raise ValueError("Expected nonempty floating CUDA weights and group size 32, 64 or 128")
    experts, k, n = weights.shape
    groups = (k + group_size - 1) // group_size
    by_output = weights.transpose(-1, -2).float()
    grouped = F.pad(by_output, (0, groups * group_size - k)).reshape(experts, n, groups, group_size)
    maximum = grouped.abs().amax(dim=-1)
    scales = torch.where(maximum > 0, (maximum / 7).clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    codes = (grouped / scales[..., None]).round().clamp(-7, 7).add_(8).to(torch.uint8)
    codes = codes.flatten(2)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return packed[..., :(k + 1) // 2].contiguous().transpose(-1, -2), scales.transpose(-1, -2).contiguous()
