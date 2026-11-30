#!/usr/bin/env python3
"""Load test SSE cho serve.py.

  python load_test.py --requests 20 --concurrency 4
  python load_test.py --url http://127.0.0.1:8000/generate --max-new-tokens 64
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/generate")
    parser.add_argument("--prompt", default="Viết một đoạn ngắn về CUDA.")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=300.0)
    return parser.parse_args()


def percentile(values, ratio):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * ratio)))
    return ordered[index]


async def one_request(client, args, semaphore):
    async with semaphore:
        started = time.perf_counter()
        first_token_at = None
        tokens = 0

        async with client.stream(
            "GET",
            args.url,
            params={
                "prompt": args.prompt,
                "max_new_tokens": args.max_new_tokens,
            },
            timeout=args.timeout,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if "error" in event:
                    raise RuntimeError(event["error"])
                token = event.get("token", "")
                if token:
                    if first_token_at is None:
                        first_token_at = time.perf_counter() - started
                    tokens += 1

        total = time.perf_counter() - started
        return {
            "ttft": first_token_at if first_token_at is not None else total,
            "total": total,
            "tokens": tokens,
        }


async def main_async(args):
    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    limits = httpx.Limits(max_connections=args.concurrency + 2)
    timeout = httpx.Timeout(args.timeout)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        started = time.perf_counter()
        tasks = [one_request(client, args, semaphore) for _ in range(args.requests)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        wall = time.perf_counter() - started

    ok = [row for row in results if isinstance(row, dict)]
    errors = [row for row in results if isinstance(row, Exception)]

    ttfts = [row["ttft"] * 1000 for row in ok]
    totals = [row["total"] * 1000 for row in ok]
    total_tokens = sum(row["tokens"] for row in ok)

    print("\n--- load test ---")
    print(f"requests:      {args.requests}")
    print(f"concurrency:   {args.concurrency}")
    print(f"ok / errors:   {len(ok)} / {len(errors)}")
    if ok:
        print(f"TTFT p50:      {percentile(ttfts, 0.50):.0f} ms")
        print(f"TTFT p95:      {percentile(ttfts, 0.95):.0f} ms")
        print(f"total p50:     {percentile(totals, 0.50):.0f} ms")
        print(f"total p95:     {percentile(totals, 0.95):.0f} ms")
        print(f"tokens/s tổng: {total_tokens / wall:.1f}")
        print(f"wall:          {wall:.2f} s")
    else:
        print("Không có request thành công.")
    if errors:
        print("\nLỗi đầu tiên:")
        print(repr(errors[0]))


def main():
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
