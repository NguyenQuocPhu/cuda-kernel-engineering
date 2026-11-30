#!/usr/bin/env python3
"""Đo baseline inference trên một GPU.

Ví dụ:
  python baseline.py --model Qwen/Qwen2.5-0.5B-Instruct --runs 3
  python baseline.py --model Qwen/Qwen2.5-1.5B-Instruct --load-in-4bit
"""

import argparse
import statistics
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Giải thích ngắn gọn CUDA là gì, trong 3 câu.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--load-in-4bit", action="store_true")
    return parser.parse_args()


def load_model(args):
    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU CUDA. Kiểm tra driver và bản PyTorch CUDA.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    kwargs = {"low_cpu_mem_usage": True}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = "auto"
    else:
        dtype = {
            "auto": torch.float16,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.dtype]
        kwargs["torch_dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if not args.load_in_4bit:
        model.to("cuda")
    model.eval()
    return model, tokenizer


def make_prompt(tokenizer, text):
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def run_once(model, tokenizer, prompt, max_new_tokens):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    result = {}

    def worker():
        with torch.inference_mode():
            result["output"] = model.generate(**kwargs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    first_token_at = None
    text = ""
    for chunk in streamer:
        if chunk:
            if first_token_at is None:
                first_token_at = time.perf_counter() - started
            text += chunk

    thread.join()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total = time.perf_counter() - started

    output = result.get("output")
    generated = 0
    if output is not None:
        generated = int(output.shape[1] - inputs["input_ids"].shape[1])

    ttft = first_token_at if first_token_at is not None else total
    tpot = (total - ttft) / max(1, generated - 1)

    return {
        "ttft_ms": ttft * 1000,
        "tpot_ms": tpot * 1000,
        "tokens": generated,
        "tokens_per_s": generated / total if total > 0 else 0,
        "total_ms": total * 1000,
        "vram_mb": (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if torch.cuda.is_available()
            else 0
        ),
        "text": text,
    }


def main():
    args = parse_args()
    model, tokenizer = load_model(args)
    prompt = make_prompt(tokenizer, args.prompt)

    for _ in range(max(0, args.warmup)):
        run_once(model, tokenizer, prompt, min(16, args.max_new_tokens))

    rows = []
    for index in range(args.runs):
        row = run_once(model, tokenizer, prompt, args.max_new_tokens)
        rows.append(row)
        print(
            f"run {index + 1}: "
            f"TTFT={row['ttft_ms']:.1f} ms  "
            f"TPOT={row['tpot_ms']:.1f} ms  "
            f"{row['tokens_per_s']:.1f} tok/s  "
            f"VRAM={row['vram_mb']:.0f} MB"
        )

    def median(key):
        return statistics.median(row[key] for row in rows)

    print("\n--- median ---")
    print(f"model:        {args.model}")
    print(f"TTFT:         {median('ttft_ms'):.1f} ms")
    print(f"TPOT:         {median('tpot_ms'):.1f} ms")
    print(f"tokens/s:     {median('tokens_per_s'):.1f}")
    print(f"total:        {median('total_ms'):.1f} ms")
    print(f"VRAM peak:    {median('vram_mb'):.0f} MB")
    print(f"output sample: {rows[-1]['text'][:160]!r}")


if __name__ == "__main__":
    main()
