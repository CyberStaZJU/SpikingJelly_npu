"""Backward-compatible aliases for the canonical Spikformer implementation."""

from ..activation_based.model.spikformer import (
    Spikformer,
    SpikformerBlock,
    SpikformerConv2dBN,
    SpikformerConv2dBNLIF,
    SpikformerMLP,
    SpikformerPatchStem,
    spikformer_s,
    spikformer_ti,
)

__all__ = [
    "Spikformer",
    "SpikformerBlock",
    "SpikformerConv2dBN",
    "SpikformerConv2dBNLIF",
    "SpikformerMLP",
    "SpikformerPatchStem",
    "spikformer_s",
    "spikformer_ti",
]
