#!/usr/bin/env python3
"""Một serving tối giản cho một GPU: FastAPI + SSE + một worker.

  python serve.py --model Qwen/Qwen2.5-0.5B-Instruct
  # http://127.0.0.1:8000/generate?prompt=Xin%20ch%C3%A0o&max_new_tokens=64
  # http://127.0.0.1:8000/health
  # http://127.0.0.1:8000/metrics
"""

import argparse
import json
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

CONFIG = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_new_tokens": 128,
    "load_in_4bit": False,
}

STATE = {
    "model": None,
    "tokenizer": None,
    "device": "cuda",
    "lock": threading.Lock(),
    "metrics_lock": threading.Lock(),
    "requests": 0,
    "tokens": 0,
    "errors": 0,
    "seconds": 0.0,
}


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("Cần GPU CUDA.")

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model"])
    kwargs = {"low_cpu_mem_usage": True}

    if CONFIG["load_in_4bit"]:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(CONFIG["model"], **kwargs)
    if not CONFIG["load_in_4bit"]:
        model.to("cuda")
    model.eval()

    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    STATE["device"] = str(model.device)


@asynccontextmanager
async def lifespan(app):
    load_model()
    yield


app = FastAPI(title="CUDA Studio Capstone", lifespan=lifespan)


def make_prompt(tokenizer, text):
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


def bump(requests=0, tokens=0, errors=0, seconds=0.0):
    with STATE["metrics_lock"]:
        STATE["requests"] += requests
        STATE["tokens"] += tokens
        STATE["errors"] += errors
        STATE["seconds"] += seconds


@app.get("/health")
def health():
    model = STATE["model"]
    if model is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {
        "status": "ok",
        "model": CONFIG["model"],
        "device": STATE["device"],
        "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
        "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
    }


@app.get("/metrics")
def metrics():
    with STATE["metrics_lock"]:
        text = (
            "# HELP cuda_studio_requests_total Số request generate.\n"
            "# TYPE cuda_studio_requests_total counter\n"
            f"cuda_studio_requests_total {STATE['requests']}\n"
            "# HELP cuda_studio_tokens_total Số token đã sinh.\n"
            "# TYPE cuda_studio_tokens_total counter\n"
            f"cuda_studio_tokens_total {STATE['tokens']}\n"
            "# HELP cuda_studio_errors_total Số request lỗi.\n"
            "# TYPE cuda_studio_errors_total counter\n"
            f"cuda_studio_errors_total {STATE['errors']}\n"
            "# HELP cuda_studio_generation_seconds_total Tổng thời gian generate.\n"
            "# TYPE cuda_studio_generation_seconds_total counter\n"
            f"cuda_studio_generation_seconds_total {STATE['seconds']:.3f}\n"
        )
    return PlainTextResponse(text, media_type="text/plain; version=0.0.4")


@app.get("/generate")
def generate(
    prompt: str = Query(..., min_length=1, max_length=8000),
    max_new_tokens: Optional[int] = Query(None, ge=1, le=512),
):
    model = STATE["model"]
    tokenizer = STATE["tokenizer"]
    if model is None:
        return JSONResponse({"error": "model is loading"}, status_code=503)

    if max_new_tokens is None:
        max_new_tokens = min(512, CONFIG["max_new_tokens"])

    text = make_prompt(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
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

    def worker():
        with torch.inference_mode():
            model.generate(**kwargs)

    def event_stream():
        started = time.perf_counter()
        generated = 0
        error = None

        with STATE["lock"]:
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            try:
                for chunk in streamer:
                    if not chunk:
                        continue
                    generated += 1
                    yield "data: " + json.dumps(
                        {"token": chunk}, ensure_ascii=False
                    ) + "\n\n"
            except Exception as exc:  # pragma: no cover - phụ thuộc runtime GPU
                error = str(exc)
                yield "data: " + json.dumps(
                    {"error": error}, ensure_ascii=False
                ) + "\n\n"
            finally:
                thread.join()

        elapsed = time.perf_counter() - started
        bump(
            requests=1,
            tokens=generated,
            errors=1 if error else 0,
            seconds=elapsed,
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=CONFIG["model"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    CONFIG["model"] = args.model
    CONFIG["max_new_tokens"] = args.max_new_tokens
    CONFIG["load_in_4bit"] = args.load_in_4bit

    print("Một GPU → một worker. Không dùng --workers > 1.")
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
