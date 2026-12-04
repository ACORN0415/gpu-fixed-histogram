"""Weight-only symmetric INT8 packing for the MoE direct scheduler."""

import torch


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
