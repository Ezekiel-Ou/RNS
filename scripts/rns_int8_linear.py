"""INT8-byte RNS reference implementation for Qwen linear projections.

Residues are stored as raw ``torch.int8`` bytes.  Values above 127 use their
two's-complement byte representation (e.g. residue 251 is stored as -5), and
are converted back to [0, 255] with ``& 0xFF`` before modular arithmetic.
"""

from __future__ import annotations

import math

import torch
from torch import nn


RNS_MODULI = (251, 241, 239, 233, 229, 227, 223, 211, 199, 197)
DECODE_MODULI = RNS_MODULI[:4]


def _modular_inverse(value: int, modulus: int) -> int:
    return pow(value, -1, modulus)


def _crt_constants(moduli: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    modulus_product = math.prod(moduli)
    coefficients = []
    for modulus in moduli:
        partial_product = modulus_product // modulus
        coefficients.append(partial_product * _modular_inverse(partial_product % modulus, modulus))
    return modulus_product, tuple(coefficients)


DECODE_PRODUCT, CRT_COEFFICIENTS = _crt_constants(DECODE_MODULI)


def encode_residues(values: torch.Tensor, moduli: torch.Tensor) -> torch.Tensor:
    """Encode signed integer values as raw INT8 residue bytes.

    The final axis corresponds to the modulus index.  Converting values in
    [128, 255] to int8 intentionally preserves their low eight bits.
    """
    residues = torch.remainder(values.to(torch.int64).unsqueeze(-1), moduli.to(torch.int64))
    return residues.to(torch.int8)


def unpack_residue_bytes(residues: torch.Tensor) -> torch.Tensor:
    """Interpret signed INT8 storage as unsigned residue bytes in [0, 255]."""
    return residues.to(torch.int32).bitwise_and(0xFF)


class RNSInt8Linear(nn.Module):
    """BF16 -> fixed-point INT32 -> 10-channel INT8 RNS -> BF16 linear layer.

    The first four moduli have product 3,368,562,317 and decode all signed
    dot-products in [-1,684,281,158, 1,684,281,158].  The remaining six
    channels are computed and can verify residue consistency, but are not
    needed for this GPU-friendly int64 CRT reconstruction.
    """

    def __init__(self, linear: nn.Linear, quant_bits: int = 8) -> None:
        super().__init__()
        if not 2 <= quant_bits <= 30:
            raise ValueError("quant_bits must be between 2 and 30")

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.quant_bits = quant_bits
        self.qmax = (1 << (quant_bits - 1)) - 1
        max_dot = self.in_features * self.qmax * self.qmax
        if max_dot > DECODE_PRODUCT // 2:
            raise ValueError(
                f"{linear.in_features=}, {quant_bits=} exceeds the signed CRT "
                "decode range; lower --quant-bits or use a wider decoder."
            )
        if max_dot > torch.iinfo(torch.int32).max:
            raise ValueError("Per-modulus accumulation can overflow int32")

        weight = linear.weight.detach().float()
        weight_scale = weight.abs().amax(dim=1, keepdim=True) / self.qmax
        weight_scale = weight_scale.clamp_min(torch.finfo(torch.float32).eps)
        qweight = torch.round(weight / weight_scale).clamp(-self.qmax, self.qmax).to(torch.int32)

        moduli = torch.tensor(RNS_MODULI, dtype=torch.int32, device=weight.device)
        self.register_buffer("moduli", moduli)
        self.register_buffer("qweight_residues", encode_residues(qweight, moduli))
        self.register_buffer("weight_scale", weight_scale.squeeze(1))
        self.register_buffer("crt_coefficients", torch.tensor(CRT_COEFFICIENTS, dtype=torch.int64))
        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", linear.bias.detach().float())

    def _decode(self, residues: torch.Tensor) -> torch.Tensor:
        """CRT-decode with the first four moduli into a signed int64 result."""
        selected = residues[..., : len(DECODE_MODULI)].to(torch.int64)
        combined = (selected * self.crt_coefficients).sum(dim=-1)
        decoded = torch.remainder(combined, DECODE_PRODUCT)
        return torch.where(decoded > DECODE_PRODUCT // 2, decoded - DECODE_PRODUCT, decoded)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dimension {self.in_features}, got {x.shape[-1]}")

        original_shape = x.shape
        x_float = x.float().reshape(-1, self.in_features)
        input_scale = x_float.abs().amax(dim=1, keepdim=True) / self.qmax
        input_scale = input_scale.clamp_min(torch.finfo(torch.float32).eps)
        qinput = torch.round(x_float / input_scale).clamp(-self.qmax, self.qmax).to(torch.int32)

        input_residues = encode_residues(qinput, self.moduli)
        output_residues = []
        for index, modulus in enumerate(RNS_MODULI):
            # The matmul operands are restored to non-negative residues first;
            # using the signed byte values directly would be mathematically wrong.
            left = unpack_residue_bytes(input_residues[..., index])
            right = unpack_residue_bytes(self.qweight_residues[..., index])
            output_residues.append(torch.remainder(torch.matmul(left, right.t()), modulus))

        residues = torch.stack(output_residues, dim=-1)
        accumulator = self._decode(residues)
        output = accumulator.float() * input_scale * self.weight_scale.unsqueeze(0)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*original_shape[:-1], self.out_features).to(dtype=x.dtype)


def replace_qwen_linears_rns(model: nn.Module, quant_bits: int) -> list[str]:
    """Replace Qwen attention and MLP projections with RNS reference layers."""
    from run_int32_qwen import TARGET_SUFFIXES

    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not name.endswith(tuple(TARGET_SUFFIXES)):
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Target {name} is {type(module).__name__}, expected nn.Linear")
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, RNSInt8Linear(module, quant_bits))
        replaced.append(name)
    if not replaced:
        raise RuntimeError("No Qwen projection layers were replaced")
    return replaced
