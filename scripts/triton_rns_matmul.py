"""Triton kernels for byte-packed RNS matrix multiplication.

The moduli are larger than signed INT8's positive range.  Residues are thus
stored as raw signed bytes, unpacked to [0, 255], centered around zero, and
passed through ``tl.dot`` as signed INT8.  The kernel compensates for that
centering exactly:

    sum(a*b) = sum((a-128)*(b-128)) + 128*sum(a-128)
               + 128*sum(b-128) + K*128*128.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from rns_int8_linear import RNS_MODULI


@triton.jit
def _rns_residue_gemm_kernel(
    q_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_qm,
    stride_qk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    MODULUS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)

    dot_accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    row_sums = tl.zeros((BLOCK_M,), tl.int32)
    column_sums = tl.zeros((BLOCK_N,), tl.int32)

    # K is specialized for each Qwen projection (1024, 2048, or 3072).
    for block_k in range(0, tl.cdiv(K, BLOCK_K)):
        k = block_k * BLOCK_K + offsets_k
        q_mask = (offsets_m[:, None] < M) & (k[None, :] < K)
        w_mask = (k[:, None] < K) & (offsets_n[None, :] < N)

        q = tl.load(q_ptr + offsets_m[:, None] * stride_qm + k[None, :] * stride_qk, mask=q_mask, other=0)
        # Q8 values are in [-127, 127], all of which are smaller than every
        # selected modulus.  This branch is the modular encoding q mod m.
        q_residue = tl.where(q < 0, q + MODULUS, q)
        q_centered = (q_residue - 128).to(tl.int8)

        w_byte = tl.load(w_ptr + k[:, None] * stride_wk + offsets_n[None, :] * stride_wn, mask=w_mask, other=0)
        w_residue = w_byte.to(tl.int32) & 0xFF
        w_centered = (w_residue - 128).to(tl.int8)

        dot_accumulator += tl.dot(q_centered, w_centered)
        row_sums += tl.sum(q_centered.to(tl.int32), axis=1)
        column_sums += tl.sum(w_centered.to(tl.int32), axis=0)

    unsigned_dot = (
        dot_accumulator
        + 128 * row_sums[:, None]
        + 128 * column_sums[None, :]
        + K * 16384
    )
    residue = unsigned_dot % MODULUS
    # Store a raw byte explicitly; residues 128..255 become -128..-1.
    raw_byte = tl.where(residue > 127, residue - 256, residue).to(tl.int8)
    output_mask = (offsets_m[:, None] < M) & (offsets_n[None, :] < N)
    tl.store(out_ptr + offsets_m[:, None] * stride_om + offsets_n[None, :] * stride_on, raw_byte, mask=output_mask)


def rns_int8_matmul(qinput: torch.Tensor, weight_residues: torch.Tensor) -> torch.Tensor:
    """Run all ten RNS residue GEMMs without materializing input residues.

    Args:
        qinput: contiguous INT32 tensor of shape [M, K] containing Q8 values.
        weight_residues: contiguous INT8 raw-byte tensor [L, N, K], where
            L == len(RNS_MODULI).
    Returns:
        Raw-byte INT8 output residues with shape [L, M, N].
    """
    if not qinput.is_cuda:
        raise ValueError("Triton RNS matmul requires CUDA tensors")
    if qinput.dtype != torch.int32 or weight_residues.dtype != torch.int8:
        raise TypeError("Expected qinput=int32 and weight_residues=int8")
    if not qinput.is_contiguous() or not weight_residues.is_contiguous():
        raise ValueError("Triton RNS matmul expects contiguous tensors")

    num_moduli, n, k = weight_residues.shape
    m, qk = qinput.shape
    if num_moduli != len(RNS_MODULI) or qk != k:
        raise ValueError("Incompatible RNS matmul shapes")

    output = torch.empty((num_moduli, m, n), device=qinput.device, dtype=torch.int8)
    block_m, block_n, block_k = 16, 32, 32
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    for modulus_index, modulus in enumerate(RNS_MODULI):
        _rns_residue_gemm_kernel[grid](
            qinput,
            weight_residues[modulus_index],
            output[modulus_index],
            m,
            n,
            k,
            qinput.stride(0),
            qinput.stride(1),
            weight_residues.stride(1),
            weight_residues.stride(2),
            output.stride(1),
            output.stride(2),
            MODULUS=modulus,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=3,
        )
    return output
