"""Run Qwen3 with selected linear layers computed through INT32 fixed point.

This is the numerical reference path for the later RNS implementation.  Each
replaced projection applies BF16 -> fixed-point INT32 -> INT32 GEMM -> BF16.
The same integer values and scales must later be used by the RNS kernels.
"""

from __future__ import annotations

import argparse
import time

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


TARGET_SUFFIXES = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
}


class Int32Linear(nn.Module):
    """A per-row/per-output-channel symmetric fixed-point linear layer.

    Integer values are stored in int32, while ``quant_bits`` controls their
    effective range.  For a K=3072 reduction, 8 bits is safely accumulated in
    int32 and is the intended starting point for four-modulus RNS.
    """

    def __init__(self, linear: nn.Linear, quant_bits: int = 8) -> None:
        super().__init__()
        if not 2 <= quant_bits <= 30:
            raise ValueError("quant_bits must be between 2 and 30")

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.quant_bits = quant_bits
        self.qmax = (1 << (quant_bits - 1)) - 1
        max_accumulator = self.in_features * self.qmax * self.qmax
        if max_accumulator > torch.iinfo(torch.int32).max:
            raise ValueError(
                f"{linear.in_features=}, {quant_bits=} can overflow an int32 "
                "accumulator; lower --quant-bits or use an int64 reference."
            )

        weight = linear.weight.detach().float()
        weight_scale = weight.abs().amax(dim=1, keepdim=True) / self.qmax
        weight_scale = weight_scale.clamp_min(torch.finfo(torch.float32).eps)
        qweight = torch.round(weight / weight_scale).clamp(-self.qmax, self.qmax)

        self.register_buffer("qweight", qweight.to(torch.int32))
        self.register_buffer("weight_scale", weight_scale.squeeze(1))
        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", linear.bias.detach().float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dimension {self.in_features}, got {x.shape[-1]}")

        original_shape = x.shape
        x_float = x.float().reshape(-1, self.in_features)
        input_scale = x_float.abs().amax(dim=1, keepdim=True) / self.qmax
        input_scale = input_scale.clamp_min(torch.finfo(torch.float32).eps)
        qinput = torch.round(x_float / input_scale).clamp(-self.qmax, self.qmax)

        # This is intentionally an integer GEMM: the RNS implementation will
        # reproduce this accumulator exactly before converting back to BF16.
        accumulator = torch.matmul(qinput.to(torch.int32), self.qweight.t())
        output = accumulator.float() * input_scale * self.weight_scale.unsqueeze(0)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*original_shape[:-1], self.out_features).to(dtype=x.dtype)


def replace_qwen_linears(model: nn.Module, quant_bits: int) -> list[str]:
    """Replace Qwen attention and MLP projections in-place."""
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not name.endswith(tuple(TARGET_SUFFIXES)):
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Target {name} is {type(module).__name__}, expected nn.Linear")
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, Int32Linear(module, quant_bits=quant_bits))
        replaced.append(name)
    if not replaced:
        raise RuntimeError("No Qwen projection layers were replaced")
    return replaced


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/Qwen3-0.6B")
    parser.add_argument("--prompt", default="Explain residue number systems in one sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--quant-bits", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--benchmark-runs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script on the GPU server.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()
    replaced = replace_qwen_linears(model, quant_bits=args.quant_bits)
    print(f"Replaced {len(replaced)} projections with INT32 fixed-point linears.")

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    generation_args = {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
    }

    with torch.inference_mode():
        for _ in range(args.warmup):
            model.generate(**generation_args)
        synchronize_if_cuda(device)

        started = time.perf_counter()
        output_ids = None
        for _ in range(args.benchmark_runs):
            output_ids = model.generate(**generation_args)
        synchronize_if_cuda(device)

    elapsed = (time.perf_counter() - started) / args.benchmark_runs
    generated = output_ids[0, inputs.input_ids.shape[1] :]
    print(tokenizer.decode(generated, skip_special_tokens=True))
    print(f"Average generation latency: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
