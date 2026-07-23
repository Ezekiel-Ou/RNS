"""Qwen RNS linear modules backed by the fused Triton residue GEMM."""

from __future__ import annotations

import torch
from torch import nn

from rns_int8_linear import RNSInt8Linear, encode_residues


class TritonRNSInt8Linear(RNSInt8Linear):
    """RNS reference numerics with the ten modular GEMMs moved into Triton."""

    def __init__(self, linear: nn.Linear, quant_bits: int = 8) -> None:
        if quant_bits > 8:
            raise ValueError(
                "The current Triton encoder specializes the fast q mod m path "
                "for Q8 values; use --quant-bits 8."
            )
        super().__init__(linear, quant_bits=quant_bits)
        # [out, in, modulus] -> [modulus, out, in] for coalesced kernel loads.
        packed_weights = self.qweight_residues.permute(2, 0, 1).contiguous()
        self.register_buffer("packed_weight_residues", packed_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            raise ValueError("TritonRNSInt8Linear requires CUDA")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dimension {self.in_features}, got {x.shape[-1]}")

        from triton_rns_matmul import rns_int8_matmul

        original_shape = x.shape
        x_float = x.float().reshape(-1, self.in_features)
        input_scale = x_float.abs().amax(dim=1, keepdim=True) / self.qmax
        input_scale = input_scale.clamp_min(torch.finfo(torch.float32).eps)
        qinput = torch.round(x_float / input_scale).clamp(-self.qmax, self.qmax).to(torch.int32).contiguous()

        raw_output_residues = rns_int8_matmul(qinput, self.packed_weight_residues)
        residues = raw_output_residues.permute(1, 2, 0).to(torch.int32).bitwise_and(0xFF)
        accumulator = self._decode(residues)
        output = accumulator.float() * input_scale * self.weight_scale.unsqueeze(0)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*original_shape[:-1], self.out_features).to(dtype=x.dtype)


def replace_qwen_linears_triton_rns(model: nn.Module, quant_bits: int) -> list[str]:
    """Replace Qwen attention and MLP projections with Triton RNS layers."""
    from run_int32_qwen import TARGET_SUFFIXES

    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not name.endswith(tuple(TARGET_SUFFIXES)):
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Target {name} is {type(module).__name__}, expected nn.Linear")
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, TritonRNSInt8Linear(module, quant_bits))
        replaced.append(name)
    if not replaced:
        raise RuntimeError("No Qwen projection layers were replaced")
    return replaced
