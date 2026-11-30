#!/usr/bin/env python3
"""Profile một lần generate bằng torch.profiler.

  python profile.py --model Qwen/Qwen2.5-0.5B-Instruct
  # Mở trace.json bằng chrome://tracing hoặc https://ui.perfetto.dev/
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", default="Viết một đoạn ngắn giải thích CUDA stream.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--trace", default="trace.json")
    parser.add_argument("--load-in-4bit", action="store_true")
    return parser.parse_args()


def load_model(args):
    if not torch.cuda.is_available():
        raise SystemExit("Cần GPU CUDA.")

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
        kwargs["torch_dtype"] = torch.float16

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


def main():
    args = parse_args()
    model, tokenizer = load_model(args)
    prompt = make_prompt(tokenizer, args.prompt)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    generate_kwargs = dict(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    # Warmup: tránh đo chi phí khởi tạo/JIT lần đầu.
    with torch.inference_mode():
        model.generate(**generate_kwargs)
    torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        with torch.inference_mode():
            model.generate(**generate_kwargs)
        torch.cuda.synchronize()

    print("\n--- top kernels by CUDA time ---")
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total",
            row_limit=25,
        )
    )

    print("\n--- top CPU ops by self CPU time ---")
    print(
        prof.key_averages().table(
            sort_by="self_cpu_time_total",
            row_limit=15,
        )
    )

    print("\n--- memory ---")
    print(torch.cuda.memory_summary())

    prof.export_chrome_trace(args.trace)
    print(f"\nĐã ghi trace: {args.trace}")
    print("Mở bằng chrome://tracing hoặc https://ui.perfetto.dev/")


if __name__ == "__main__":
    main()
