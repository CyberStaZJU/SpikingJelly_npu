"""Shared helpers for grouped normalization through time."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


def has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
        or module_hooks._global_backward_hooks
        or module_hooks._global_backward_pre_hooks
    )


def can_pack_bntt(modules: nn.ModuleList, sequence: Tensor) -> bool:
    first = modules[0]
    return len(modules) == sequence.shape[0] and all(
        type(norm) in (nn.BatchNorm1d, nn.BatchNorm2d)
        and "forward" not in vars(norm)
        and norm.num_features == sequence.shape[2]
        and norm.affine
        and norm.track_running_stats
        and all(
            value is not None and value.device == sequence.device and value.dtype == torch.float32
            for value in (norm.weight, norm.bias, norm.running_mean, norm.running_var)
        )
        and norm.training == first.training
        and norm.eps == first.eps
        and norm.momentum == first.momentum
        and not has_module_hooks(norm)
        for norm in modules
    ) and first.momentum is not None


def fix_singleton_layout(sequence: Tensor) -> Tensor:
    if sequence.device.type == "npu" and sequence.ndim == 5 and sequence.shape[1] == 1:
        from torch_npu import get_npu_format

        if int(get_npu_format(sequence)) == 0:
            # A size-one transpose or stack can retain the rank-four NCHW tag.
            return sequence.flatten(2).clone().view(sequence.shape)
    return sequence


def batched_bntt(modules: nn.ModuleList, sequence: Tensor) -> Tensor:
    """Give each (time, channel) pair its own BatchNorm channel."""
    time, batch, channels, *spatial = sequence.shape
    first = modules[0]
    with torch.autocast(device_type=sequence.device.type, enabled=False):
        packed = sequence.transpose(0, 1).reshape(batch, time * channels, *spatial).float()
        weight = torch.cat([norm.weight for norm in modules])
        bias = torch.cat([norm.bias for norm in modules])
        mean = torch.cat([norm.running_mean for norm in modules])
        variance = torch.cat([norm.running_var for norm in modules])
        result = F.batch_norm(
            packed, mean, variance, weight, bias, first.training, first.momentum, first.eps
        )
        if first.training:
            with torch.no_grad():
                for norm, updated_mean, updated_variance in zip(
                    modules, mean.split(channels), variance.split(channels), strict=True
                ):
                    norm.running_mean.copy_(updated_mean)
                    norm.running_var.copy_(updated_variance)
                    norm.num_batches_tracked.add_(1)
        normalized = result.reshape(batch, time, channels, *spatial).transpose(0, 1).contiguous()
        return fix_singleton_layout(normalized)


def eval_coefficients(modules: nn.ModuleList, spatial_size: int) -> tuple[Tensor, Tensor]:
    """Fold frozen BNTT into a scale and offset for each neuron and time step."""
    first = modules[0]
    with torch.no_grad(), torch.autocast(device_type=first.weight.device.type, enabled=False):
        weights = torch.stack([norm.weight for norm in modules])
        variances = torch.stack([norm.running_var for norm in modules])
        means = torch.stack([norm.running_mean for norm in modules])
        biases = torch.stack([norm.bias for norm in modules])
        # CANN BNInfer uses sqrt followed by division. Multiplying by the
        # reciprocal can round differently and change threshold decisions.
        scale = weights / torch.sqrt(variances + first.eps)
        shift = biases - scale * means
        return (
            scale.repeat_interleave(spatial_size, dim=1),
            shift.repeat_interleave(spatial_size, dim=1),
        )
