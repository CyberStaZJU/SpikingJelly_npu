"""Graph-safe, packed-time components for federated SNN workloads.

These modules use per-forward membrane state rather than persistent module memory.
That matches common FedSNN image classifiers, prevents state leakage across client
batches, and makes the complete fixed-shape forward safe for NPUGraph capture.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ._bntt import batched_bntt, can_pack_bntt, eval_coefficients, has_module_hooks
from .activation_based import _aspy, layer, surrogate
from .npu.amp import is_npu_bf16_autocast_active


class PoissonEncoder(nn.Module):
    """Encode normalized inputs into a ``[T, N, ...]`` Bernoulli spike tensor."""

    def __init__(self, time_steps: int) -> None:
        super().__init__()
        if time_steps <= 0:
            raise ValueError("time_steps must be positive")
        self.time_steps = int(time_steps)

    def forward(self, inputs: Tensor) -> Tensor:
        expanded = inputs.unsqueeze(0).expand(self.time_steps, *inputs.shape)
        return (torch.rand_like(expanded) <= expanded).to(inputs)


class MultiStepIF(nn.Module):
    """Graph-safe IF scan with zero membrane at the start of every forward."""

    def __init__(
        self,
        v_threshold: float = 1.0,
        v_reset: float | None = None,
        surrogate_function: surrogate.SurrogateFunctionBase | None = None,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        self.v_threshold = float(v_threshold)
        self.v_reset = None if v_reset is None else float(v_reset)
        self.surrogate_function = (
            surrogate.ATan() if surrogate_function is None else surrogate_function
        )
        self.detach_reset = bool(detach_reset)

    def forward(self, current_seq: Tensor) -> Tensor:
        state_dtype = torch.float32 if is_npu_bf16_autocast_active() else current_seq.dtype
        membrane = torch.zeros(
            current_seq.shape[1:], dtype=state_dtype, device=current_seq.device
        )
        spikes = []
        for t in range(current_seq.shape[0]):
            membrane = membrane + current_seq[t].to(dtype=state_dtype)
            spike = self.surrogate_function(membrane - self.v_threshold)
            reset_spike = spike.detach() if self.detach_reset else spike
            if self.v_reset is None:
                membrane = membrane - reset_spike * self.v_threshold
            else:
                membrane = reset_spike * self.v_reset + (1.0 - reset_spike) * membrane
            spikes.append(spike)
        output = torch.stack(spikes)
        if is_npu_bf16_autocast_active() and current_seq.dtype == torch.bfloat16:
            return output.to(dtype=current_seq.dtype)
        return output


class FedSNNDecayLIF(nn.Module):
    """Stateless FedSNN decay-LIF scan with an exact optional AsPy route.

    Every forward starts from a zero membrane and returns only the spike
    sequence. The native ABI remains FP32. A BF16 public input uses an explicit
    FP32 AsPy island and casts the public spike sequence back to BF16; this is
    not a BF16-native kernel. Inputs must otherwise be contiguous,
    storage-offset-zero NPU tensors with a spiking ATan surrogate, soft reset,
    and detached reset. All unsupported requests fall back before execution,
    unless ``backend_strict=True``.
    """

    def __init__(
        self,
        membrane_decay: float,
        v_threshold: float = 1.0,
        surrogate_function: surrogate.SurrogateFunctionBase | None = None,
        *,
        backend: str = "torch",
        backend_strict: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(membrane_decay, float) or not 0.0 <= membrane_decay <= 1.0:
            raise ValueError("membrane_decay must be a float in [0, 1]")
        if not math.isfinite(v_threshold):
            raise ValueError("v_threshold must be finite")
        if backend not in {"torch", "aspy"}:
            raise NotImplementedError("DecayLIF backend must be 'torch' or 'aspy'")
        self.membrane_decay = membrane_decay
        self.v_threshold = float(v_threshold)
        self.surrogate_function = (
            surrogate.ATan() if surrogate_function is None else surrogate_function
        )
        if isinstance(self.surrogate_function, surrogate.ATan) and (
            not math.isfinite(self.surrogate_function.alpha) or self.surrogate_function.alpha <= 0.0
        ):
            raise ValueError("ATan surrogate alpha must be finite and positive")
        self.backend = backend
        self.backend_strict = bool(backend_strict)
        self.last_backend_route = _aspy.eager_route(
            backend,
            "backend has not executed yet",
            logical_operation="fedsnn.decay_lif",
            reason_code="route.not_executed",
            training=self.training,
        )

    def _torch_forward(self, current_seq: Tensor) -> Tensor:
        state_dtype = (
            torch.float32
            if (self.backend == "aspy" and current_seq.dtype == torch.bfloat16)
            or is_npu_bf16_autocast_active()
            else current_seq.dtype
        )
        membrane = torch.zeros(
            current_seq.shape[1:],
            dtype=state_dtype,
            device=current_seq.device,
        )
        spikes = []
        for t in range(current_seq.shape[0]):
            charged = membrane * self.membrane_decay
            charged = charged + current_seq[t].to(dtype=state_dtype)
            spike = self.surrogate_function(charged - self.v_threshold)
            membrane = charged - spike.detach() * self.v_threshold
            spikes.append(spike)
        output = torch.stack(spikes)
        if current_seq.dtype == torch.bfloat16 and output.dtype != current_seq.dtype:
            output = output.to(dtype=current_seq.dtype)
        return output

    def forward(self, current_seq: Tensor) -> Tensor:
        if current_seq.ndim < 2:
            raise ValueError(f"expected [T, N, ...], got shape={tuple(current_seq.shape)}")
        if current_seq.shape[0] == 0:
            raise ValueError("DecayLIF requires at least one time step")
        if current_seq[0].numel() == 0:
            raise ValueError("DecayLIF requires at least one neuron per time step")
        if self.backend != "aspy":
            self.last_backend_route = _aspy.eager_route(
                self.backend,
                f"backend={self.backend!r} uses the exact PyTorch implementation",
                logical_operation="fedsnn.decay_lif",
                reason_code="torch.explicit",
                training=self.training,
            )
            return self._torch_forward(current_seq)

        spike_seq, route = _aspy.try_fedsnn_decay_lif(
            current_seq,
            membrane_decay=self.membrane_decay,
            v_threshold=self.v_threshold,
            surrogate_function=self.surrogate_function,
            strict=self.backend_strict,
            training=self.training,
            requested_backend=self.backend,
        )
        self.last_backend_route = route
        if spike_seq is None:
            return self._torch_forward(current_seq)
        return spike_seq

    def extra_repr(self) -> str:
        return (
            f"membrane_decay={self.membrane_decay}, "
            f"v_threshold={self.v_threshold}, backend={self.backend}, "
            f"backend_strict={self.backend_strict}"
        )


    def forward_bntt_eval(self, current_seq: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        """Apply frozen BNTT and DecayLIF to a [T, N, ...] FP32 or BF16 input.

        Scale and shift are FP32 [T, F] tensors, where F is the product of the
        trailing input dimensions. The result uses FP32. Call in evaluation
        mode and inside no_grad or inference_mode.
        """
        if self.training or torch.is_grad_enabled():
            raise ValueError("forward_bntt_eval requires eval() and no_grad or inference_mode")
        if (
            current_seq.ndim < 3
            or current_seq.numel() == 0
            or current_seq.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError("current_seq must be nonempty FP32 or BF16 [T, N, ...]")
        expected_shape = (current_seq.shape[0], math.prod(current_seq.shape[2:]))
        if any(
            value.shape != expected_shape
            or value.dtype != torch.float32
            or value.device != current_seq.device
            for value in (scale, shift)
        ):
            raise ValueError("scale and shift must be FP32 [T, F] on the current_seq device")

        if (
            self.backend == "aspy"
            and type(self.surrogate_function) is surrogate.ATan
            and self.surrogate_function.spiking
            and not has_module_hooks(self)
        ):
            result = _aspy.try_fedsnn_bntt_decay_lif_eval(
                current_seq,
                coefficients=lambda: (scale, shift),
                membrane_decay=self.membrane_decay,
                v_threshold=self.v_threshold,
                strict=self.backend_strict,
            )
            if result is not None:
                spikes, self.last_backend_route = result
                return spikes

        with torch.autocast(device_type=current_seq.device.type, enabled=False):
            normalized = current_seq.float().flatten(2) * scale.unsqueeze(1)
            normalized = normalized + shift.unsqueeze(1)
            return self(normalized.reshape(current_seq.shape).contiguous())


DecayLIF = FedSNNDecayLIF


class MultiStepLIF(nn.Module):
    """Graph-safe LIF scan with zero membrane at the start of every forward."""

    def __init__(
        self,
        tau: float = 2.0,
        decay_input: bool = False,
        v_threshold: float = 1.0,
        v_reset: float | None = None,
        surrogate_function: surrogate.SurrogateFunctionBase | None = None,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        if tau <= 1.0:
            raise ValueError("tau must be greater than 1")
        self.tau = float(tau)
        self.decay_input = bool(decay_input)
        self.v_threshold = float(v_threshold)
        self.v_reset = None if v_reset is None else float(v_reset)
        self.surrogate_function = (
            surrogate.ATan() if surrogate_function is None else surrogate_function
        )
        self.detach_reset = bool(detach_reset)

    def forward(self, current_seq: Tensor) -> Tensor:
        state_dtype = torch.float32 if is_npu_bf16_autocast_active() else current_seq.dtype
        membrane = torch.zeros(
            current_seq.shape[1:], dtype=state_dtype, device=current_seq.device
        )
        spikes = []
        reset = 0.0 if self.v_reset is None else self.v_reset
        for t in range(current_seq.shape[0]):
            current = current_seq[t].to(dtype=state_dtype)
            if self.decay_input:
                membrane = membrane + (current - (membrane - reset)) / self.tau
            else:
                membrane = membrane - (membrane - reset) / self.tau + current
            spike = self.surrogate_function(membrane - self.v_threshold)
            reset_spike = spike.detach() if self.detach_reset else spike
            if self.v_reset is None:
                membrane = membrane - reset_spike * self.v_threshold
            else:
                membrane = reset_spike * self.v_reset + (1.0 - reset_spike) * membrane
            spikes.append(spike)
        output = torch.stack(spikes)
        if is_npu_bf16_autocast_active() and current_seq.dtype == torch.bfloat16:
            return output.to(dtype=current_seq.dtype)
        return output


def _bntt_forward(
    layers: nn.ModuleList, input_seq: Tensor, *, packed: bool, sequence_rank: int
) -> Tensor:
    mixed_precision = is_npu_bf16_autocast_active()
    if (
        packed
        and input_seq.device.type == "npu"
        and input_seq.ndim == sequence_rank
        and input_seq.numel() > 0
        and (
            input_seq.dtype == torch.float32
            or (mixed_precision and input_seq.dtype == torch.bfloat16)
        )
        and len(layers) > 0
        and layers[0].training
        and math.prod(input_seq.shape[1:2] + input_seq.shape[3:]) > 1
        and can_pack_bntt(layers, input_seq)
    ):
        output = batched_bntt(layers, input_seq)
        return output.to(dtype=input_seq.dtype) if mixed_precision else output

    if mixed_precision:
        with torch.autocast(device_type="npu", enabled=False):
            output = torch.stack(
                [layers[t](input_seq[t].float()) for t in range(input_seq.shape[0])]
            )
        return output.to(dtype=input_seq.dtype)
    return torch.stack([layers[t](input_seq[t]) for t in range(input_seq.shape[0])])


def bntt_eval_coefficients(bntt: BNTT1d | BNTT2d, spatial_size: int = 1) -> tuple[Tensor, Tensor]:
    """Prepare the affine coefficients from an evaluation-mode FP32 BNTT layer."""
    if spatial_size < 1:
        raise ValueError("spatial_size must be positive")
    if any(
        norm.training or not norm.affine or not norm.track_running_stats
        or norm.eps != bntt.layers[0].eps
        or norm.weight.dtype != torch.float32
        for norm in bntt.layers
    ):
        raise ValueError("expected frozen affine FP32 BatchNorm with matching eps")
    return eval_coefficients(bntt.layers, spatial_size)


class BNTT1d(nn.Module):
    """Per-step BatchNorm1d with optional grouped Ascend training."""

    def __init__(
        self,
        time_steps: int,
        num_features: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        packed: bool = False,
    ) -> None:
        super().__init__()
        if time_steps <= 0:
            raise ValueError("time_steps must be positive")
        self.time_steps = int(time_steps)
        self.packed = bool(packed)
        self.layers = nn.ModuleList(
            [
                nn.BatchNorm1d(num_features, eps, momentum, affine, track_running_stats)
                for _ in range(self.time_steps)
            ]
        )

    def forward(self, input_seq: Tensor) -> Tensor:
        if input_seq.shape[0] != self.time_steps:
            raise ValueError(
                f"expected T={self.time_steps}, got input shape={tuple(input_seq.shape)}"
            )
        return _bntt_forward(
            self.layers, input_seq, packed=getattr(self, "packed", False), sequence_rank=3
        )


class BNTT2d(nn.Module):
    """Per-step BatchNorm2d with optional grouped Ascend training."""

    def __init__(
        self,
        time_steps: int,
        num_features: int,
        *,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        packed: bool = False,
    ) -> None:
        super().__init__()
        if time_steps <= 0:
            raise ValueError("time_steps must be positive")
        self.time_steps = int(time_steps)
        self.packed = bool(packed)
        self.layers = nn.ModuleList(
            [
                nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
                for _ in range(self.time_steps)
            ]
        )

    def forward(self, input_seq: Tensor) -> Tensor:
        if input_seq.shape[0] != self.time_steps:
            raise ValueError(
                f"expected T={self.time_steps}, got input shape={tuple(input_seq.shape)}"
            )
        return _bntt_forward(
            self.layers, input_seq, packed=getattr(self, "packed", False), sequence_rank=5
        )


class PackedBNTTConvNet(nn.Module):
    """Compact image SNN exercising Poisson, Conv, BNTT, LIF, pool, and readout.

    ``forward_current_seq`` is the accelerated shipped path. Stateless ANN
    operators consume ``[T, N, ...]`` tensors and flatten the first two axes,
    yielding larger, more efficient NPU kernels. ``forward_current_seq_stepwise``
    is an equivalent reference useful for parity tests and honest benchmarks.
    """

    _spikingjelly_npu_graph_safe = True

    def __init__(
        self,
        input_channels: int,
        classes: int,
        time_steps: int,
        *,
        channels: tuple[int, int] = (32, 64),
        hidden_features: int = 128,
        tau: float = 2.0,
        threshold: float = 1.0,
        surrogate_alpha: float = 2.0,
        pooled_size: int = 4,
    ) -> None:
        super().__init__()
        c1, c2 = channels
        self.time_steps = int(time_steps)
        self.encoder = PoissonEncoder(time_steps)
        self.conv1 = layer.Conv2d(input_channels, c1, 3, padding=1, bias=False, step_mode="m")
        self.bntt1 = BNTT2d(time_steps, c1)
        self.neuron1 = MultiStepLIF(
            tau=tau,
            decay_input=False,
            v_threshold=threshold,
            v_reset=None,
            surrogate_function=surrogate.ATan(alpha=surrogate_alpha),
            detach_reset=True,
        )
        self.pool1 = layer.AvgPool2d(2, 2, step_mode="m")
        self.conv2 = layer.Conv2d(c1, c2, 3, padding=1, bias=False, step_mode="m")
        self.bntt2 = BNTT2d(time_steps, c2)
        self.neuron2 = MultiStepLIF(
            tau=tau,
            decay_input=False,
            v_threshold=threshold,
            v_reset=None,
            surrogate_function=surrogate.ATan(alpha=surrogate_alpha),
            detach_reset=True,
        )
        self.pool2 = layer.AdaptiveAvgPool2d((pooled_size, pooled_size), step_mode="m")
        self.flatten = layer.Flatten(step_mode="m")
        self.fc1 = layer.Linear(
            c2 * pooled_size * pooled_size,
            hidden_features,
            bias=False,
            step_mode="m",
        )
        self.bntt3 = BNTT1d(time_steps, hidden_features)
        self.neuron3 = MultiStepLIF(
            tau=tau,
            decay_input=False,
            v_threshold=threshold,
            v_reset=None,
            surrogate_function=surrogate.ATan(alpha=surrogate_alpha),
            detach_reset=True,
        )
        self.readout = layer.Linear(hidden_features, classes, step_mode="m")

    def forward_current_seq(self, input_seq: Tensor) -> Tensor:
        if input_seq.shape[0] != self.time_steps:
            raise ValueError(
                f"expected T={self.time_steps}, got input shape={tuple(input_seq.shape)}"
            )
        spikes = self.neuron1(self.bntt1(self.conv1(input_seq)))
        spikes = self.neuron2(self.bntt2(self.conv2(self.pool1(spikes))))
        spikes = self.neuron3(self.bntt3(self.fc1(self.flatten(self.pool2(spikes)))))
        logits = self.readout(spikes)
        if is_npu_bf16_autocast_active():
            with torch.autocast(device_type="npu", enabled=False):
                return logits.float().mean(0)
        return logits.mean(0)

    def forward_current_seq_stepwise(self, input_seq: Tensor) -> Tensor:
        if input_seq.shape[0] != self.time_steps:
            raise ValueError(
                f"expected T={self.time_steps}, got input shape={tuple(input_seq.shape)}"
            )
        currents = torch.stack(
            [
                layer._fp32_island_forward(
                    self.bntt1.layers[t],
                    torch.nn.functional.conv2d(
                        input_seq[t],
                        self.conv1.weight,
                        self.conv1.bias,
                        self.conv1.stride,
                        self.conv1.padding,
                        self.conv1.dilation,
                        self.conv1.groups,
                    ),
                )
                for t in range(self.time_steps)
            ]
        )
        spikes = self.neuron1(currents)
        currents = torch.stack(
            [
                layer._fp32_island_forward(
                    self.bntt2.layers[t],
                    torch.nn.functional.conv2d(
                        layer._fp32_island_forward(
                            lambda value: torch.nn.functional.avg_pool2d(value, 2, 2),
                            spikes[t],
                        ),
                        self.conv2.weight,
                        self.conv2.bias,
                        self.conv2.stride,
                        self.conv2.padding,
                        self.conv2.dilation,
                        self.conv2.groups,
                    ),
                )
                for t in range(self.time_steps)
            ]
        )
        spikes = self.neuron2(currents)
        currents = []
        for t in range(self.time_steps):
            pooled = layer._fp32_island_forward(
                lambda value: torch.nn.functional.adaptive_avg_pool2d(
                    value, self.pool2.output_size
                ),
                spikes[t],
            )
            flattened = torch.flatten(pooled, 1)
            current = torch.nn.functional.linear(flattened, self.fc1.weight, self.fc1.bias)
            currents.append(layer._fp32_island_forward(self.bntt3.layers[t], current))
        spikes = self.neuron3(torch.stack(currents))
        logits = torch.stack(
            [
                torch.nn.functional.linear(spikes[t], self.readout.weight, self.readout.bias)
                for t in range(self.time_steps)
            ]
        )
        if is_npu_bf16_autocast_active():
            with torch.autocast(device_type="npu", enabled=False):
                return logits.float().mean(0)
        return logits.mean(0)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.forward_current_seq(self.encoder(inputs))


class PackedBNTTMLP(nn.Module):
    """Small FedSNN canary that packs ANN work over ``T*N``.

    Input is an already encoded current sequence ``[T, N, in_features]``. The
    hidden linear layer runs once on ``T*N`` rather than once per timestep. The
    timestep scan remains explicit so spike dynamics and BNTT semantics remain
    transparent. Logits are the mean output current over time.
    """

    _spikingjelly_npu_graph_safe = True

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        time_steps: int,
        *,
        tau: float = 2.0,
        threshold: float = 1.0,
        surrogate_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.time_steps = int(time_steps)
        self.fc1 = layer.Linear(in_features, hidden_features, step_mode="m")
        self.bntt1 = BNTT1d(time_steps, hidden_features)
        self.neuron1 = MultiStepLIF(
            tau=tau,
            decay_input=False,
            v_threshold=threshold,
            v_reset=None,
            surrogate_function=surrogate.ATan(alpha=surrogate_alpha),
            detach_reset=True,
        )
        self.fc2 = layer.Linear(hidden_features, out_features, step_mode="m")

    def forward(self, current_seq: Tensor, return_spikes: bool = False):
        if current_seq.shape[0] != self.time_steps:
            raise ValueError(
                f"expected T={self.time_steps}, got input shape={tuple(current_seq.shape)}"
            )
        hidden_current = self.fc1(current_seq)
        hidden_spikes = self.neuron1(self.bntt1(hidden_current))
        output_current = self.fc2(hidden_spikes)
        if is_npu_bf16_autocast_active():
            with torch.autocast(device_type="npu", enabled=False):
                logits = output_current.float().mean(0)
        else:
            logits = output_current.mean(0)
        if return_spikes:
            return logits, hidden_spikes
        return logits


__all__ = [
    "PoissonEncoder",
    "MultiStepIF",
    "FedSNNDecayLIF",
    "DecayLIF",
    "MultiStepLIF",
    "BNTT1d",
    "BNTT2d",
    "bntt_eval_coefficients",
    "PackedBNTTConvNet",
    "PackedBNTTMLP",
]
