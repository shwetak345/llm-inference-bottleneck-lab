# Simulates multi-turn context growth toward high KV-cache occupancy, then injects
# small no-RAG probes and optionally snapshots vLLM Prometheus metrics.

import argparse
import asyncio
import csv
import json
import os
import re
import time
from pathlib import Path
import httpx

URL = os.getenv("VLLM_URL", "http://localhost:8000/v1/chat/completions")
METRICS_URL = os.getenv("VLLM_METRICS_URL", "http://localhost:8000/metrics")
MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
API_KEY = os.getenv("VLLM_API_KEY", "")

METRIC_RE = re.compile(r"^(vllm:(?:kv_cache_usage_perc|num_preemptions|num_requests_waiting))\b.*?\s+([0-9eE.+\-]+)$")


async def fetch_metrics(client: httpx.AsyncClient) -> dict[str, float]:
    try:
        resp = await client.get(METRICS_URL, timeout=5.0)
        resp.raise_for_status()
    except httpx.HTTPError:
        return {}
    out: dict[str, float] = {}
    for line in resp.text.splitlines():
        m = METRIC_RE.match(line.strip())
        if m:
            name, val = m.group(1), float(m.group(2))
            out[name] = out.get(name, 0.0) + val if "preemptions" in name else val
    return out


async def send_chat(client: httpx.AsyncClient, messages: list[dict], max_tokens: int, tag: str) -> dict:
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    tokens = 0
    status = 0

    async with client.stream("POST", URL, headers=headers, json=payload) as r:
        status = r.status_code
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                tokens += 1

    total_ms = (time.perf_counter() - t0) * 1000
    ttft_ms = ((first_tok_t - t0) * 1000) if first_tok_t else None
    tpot_ms = (
        ((last_tok_t - first_tok_t) * 1000 / (tokens - 1))
        if (first_tok_t and last_tok_t and tokens > 1)
        else None
    )

    ttft_str = f"{ttft_ms:.1f}ms" if ttft_ms is not None else "n/a"
    tpot_str = f"{tpot_ms:.1f}ms" if tpot_ms is not None else "n/a"
    print(f"{tag}: status={status} tokens={tokens} ttft={ttft_str} tpot={tpot_str} total={total_ms:.1f}ms")
    return {
        "tag": tag,
        "status": status,
        "tokens": tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
    }


async def main(sessions: int, turns: int, out_csv: Path) -> None:
    rag_seed = "Policy note: rotate API keys every 90 days. " * 120
    histories = [
        [{"role": "user", "content": f"Context:\n{rag_seed}\nStart session {i}."}]
        for i in range(sessions)
    ]
    rows: list[dict] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        baseline = await fetch_metrics(client)
        if baseline:
            print(f"baseline_metrics: {baseline}")

        for turn in range(1, turns + 1):
            res = await asyncio.gather(
                *(send_chat(client, h, 160, f"sess_t{turn}") for h in histories)
            )
            rows.extend(res)

            for h in histories:
                h.append({"role": "assistant", "content": "Acknowledged context and constraints." * 20})
                h.append({"role": "user", "content": f"Follow-up {turn}: summarize key rules briefly."})

            if turn in (max(1, turns - 2), turns):
                probes = [[{"role": "user", "content": "What is 2+2?"}] for _ in range(2)]
                probe_res = await asyncio.gather(
                    *(send_chat(client, p, 32, f"probe_t{turn}") for p in probes)
                )
                rows.extend(probe_res)
                snap = await fetch_metrics(client)
                if snap:
                    print(f"metrics_t{turn}: {snap}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "status", "tokens", "ttft_ms", "tpot_ms", "total_ms"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=6)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("results/kv_cache_exhaustion.csv"))
    args = parser.parse_args()
    asyncio.run(main(args.sessions, args.turns, args.out))