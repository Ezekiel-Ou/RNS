"""Evaluate answer-continuation perplexity on the local TriviaQA JSONL file.

For each record, the model receives ``Question: ...\nAnswer:`` and PPL is
computed only over the reference answer tokens.  This lets BF16, INT32, and
later RNS runs use exactly the same prompts, answers, scales, and token count.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_int32_qwen import replace_qwen_linears
from rns_int8_linear import replace_qwen_linears_rns
from triton_rns_linear import replace_qwen_linears_triton_rns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="models/Qwen3-0.6B")
    parser.add_argument("--dataset-path", default="dataset/trivia_qa_validation_2000.jsonl")
    parser.add_argument("--mode", choices=("bf16", "int32", "rns", "rns-triton"), default="int32")
    parser.add_argument("--quant-bits", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--output-path", default=None)
    parser.add_argument(
        "--profile-batches",
        type=int,
        default=0,
        help="Profile this many initial batches with torch.profiler; 0 disables trace export.",
    )
    parser.add_argument(
        "--profile-dir",
        default="profiles",
        help="Directory for profiler Chrome traces and operator tables.",
    )
    parser.add_argument(
        "--reference-result",
        default=None,
        help="Optional BF16 metrics JSON; adds PPL increase percentage to this run.",
    )
    return parser.parse_args()


def load_records(path: Path, max_samples: int) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as data_file:
        for line in data_file:
            row = json.loads(line)
            if not row["answer"].strip():
                continue
            records.append(row)
            if len(records) == max_samples:
                break
    if not records:
        raise ValueError(f"No answer-bearing rows found in {path}")
    return records


def encode_record(
    tokenizer: AutoTokenizer,
    record: dict[str, str],
    max_length: int,
) -> tuple[list[int], list[int]] | None:
    prompt = f"Question: {record['question']}\nAnswer:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    answer_ids = tokenizer.encode(" " + record["answer"], add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        answer_ids.append(tokenizer.eos_token_id)

    input_ids = (prompt_ids + answer_ids)[:max_length]
    answer_start = len(prompt_ids)
    if answer_start >= len(input_ids):
        return None
    labels = [-100] * answer_start + input_ids[answer_start:]
    return input_ids, labels


def make_batch(
    encoded: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    max_length = max(len(input_ids) for input_ids, _ in encoded)
    input_batch: list[list[int]] = []
    label_batch: list[list[int]] = []
    attention_batch: list[list[int]] = []
    for input_ids, labels in encoded:
        padding = max_length - len(input_ids)
        input_batch.append(input_ids + [pad_token_id] * padding)
        label_batch.append(labels + [-100] * padding)
        attention_batch.append([1] * len(input_ids) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_batch, dtype=torch.long, device=device),
        "labels": torch.tensor(label_batch, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_batch, dtype=torch.long, device=device),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.profile_batches < 0:
        raise ValueError("--profile-batches must be non-negative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script on the GPU server.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()
    if args.mode == "int32":
        replaced = replace_qwen_linears(model, quant_bits=args.quant_bits)
        print(f"Replaced {len(replaced)} projections with INT32 fixed-point linears.")
    elif args.mode == "rns":
        replaced = replace_qwen_linears_rns(model, quant_bits=args.quant_bits)
        print(f"Replaced {len(replaced)} projections with 10-channel INT8 RNS linears.")
    elif args.mode == "rns-triton":
        replaced = replace_qwen_linears_triton_rns(model, quant_bits=args.quant_bits)
        print(f"Replaced {len(replaced)} projections with Triton INT8 RNS linears.")

    encoded: list[tuple[list[int], list[int]]] = []
    for record in load_records(Path(args.dataset_path), args.max_samples):
        item = encode_record(tokenizer, record, args.max_length)
        if item is not None:
            encoded.append(item)
    if not encoded:
        raise ValueError("No examples retained after max-length truncation")

    total_nll = 0.0
    total_tokens = 0
    profile_path: Path | None = None
    profiler = None
    if args.profile_batches:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
        )
        profiler.start()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(encoded), args.batch_size)):
            batch = make_batch(encoded[start : start + args.batch_size], tokenizer.pad_token_id, device)
            with torch.profiler.record_function(f"{args.mode}_model_forward"):
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                ).logits
            shifted_logits = logits[:, :-1, :].float()
            shifted_labels = batch["labels"][:, 1:]
            total_nll += functional.cross_entropy(
                shifted_logits.reshape(-1, shifted_logits.size(-1)),
                shifted_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
            total_tokens += (shifted_labels != -100).sum().item()

            completed = min(start + args.batch_size, len(encoded))
            if completed % 100 == 0 or completed == len(encoded):
                print(f"Processed {completed}/{len(encoded)} examples")

            if profiler is not None:
                profiler.step()
                if batch_index + 1 == args.profile_batches:
                    profile_directory = Path(args.profile_dir)
                    profile_directory.mkdir(parents=True, exist_ok=True)
                    profile_path = profile_directory / f"{args.mode}_triviaqa_ppl_trace.json"
                    profiler.stop()
                    profiler.export_chrome_trace(str(profile_path))
                    table_path = profile_directory / f"{args.mode}_triviaqa_ppl_operators.txt"
                    table_path.write_text(
                        profiler.key_averages().table(sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total", row_limit=40),
                        encoding="utf-8",
                    )
                    profiler = None

    if profiler is not None:
        profile_directory = Path(args.profile_dir)
        profile_directory.mkdir(parents=True, exist_ok=True)
        profile_path = profile_directory / f"{args.mode}_triviaqa_ppl_trace.json"
        profiler.stop()
        profiler.export_chrome_trace(str(profile_path))
        table_path = profile_directory / f"{args.mode}_triviaqa_ppl_operators.txt"
        table_path.write_text(
            profiler.key_averages().table(sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total", row_limit=40),
            encoding="utf-8",
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - started

    average_nll = total_nll / total_tokens
    result = {
        "mode": args.mode,
        "quant_bits": args.quant_bits if args.mode in {"int32", "rns", "rns-triton"} else None,
        "dataset_path": args.dataset_path,
        "scored_field": "answer",
        "examples": len(encoded),
        "answer_tokens": total_tokens,
        "mean_negative_log_likelihood": average_nll,
        "perplexity": math.exp(average_nll),
        "evaluation_seconds": elapsed_seconds,
        "examples_per_second": len(encoded) / elapsed_seconds,
        "answer_tokens_per_second": total_tokens / elapsed_seconds,
    }
    if profile_path is not None:
        result["profiler_trace"] = str(profile_path)
    if args.reference_result is not None:
        reference = json.loads(Path(args.reference_result).read_text(encoding="utf-8"))
        reference_ppl = reference["perplexity"]
        result["reference_perplexity"] = reference_ppl
        result["ppl_increase_percent"] = (result["perplexity"] / reference_ppl - 1.0) * 100.0
    output_path = Path(
        args.output_path
        or f"results/{args.mode}_triviaqa_answer_ppl_{len(encoded)}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
