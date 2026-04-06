#!/usr/bin/env python3
"""
Benchmark Ollama model served via Docker/Ollama API.

What this script measures:
1) Throughput (tokens/second): prompt eval and generation eval.
2) Smoothness: jitter of streamed chunks (p50/p95/max gap in ms).
3) Basic quality: keyword overlap against simple reference answers.
4) Hallucination tendency: checks whether model admits uncertainty.

Usage examples:
  python ollama_benchmark.py --model llama3.1:8b
  python ollama_benchmark.py --model qwen2.5:7b --host http://localhost:11434 --runs 3
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Tuple


DEFAULT_HOST = "http://localhost:11434"


@dataclass
class StreamMetrics:
    total_time_s: float
    chunk_count: int
    first_chunk_latency_s: float
    gap_p50_ms: float
    gap_p95_ms: float
    gap_max_ms: float
    text: str
    prompt_eval_count: int
    prompt_eval_duration_s: float
    eval_count: int
    eval_duration_s: float
    prompt_tps: float
    gen_tps: float


def percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * p
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    w = rank - low
    return sorted_values[low] * (1 - w) + sorted_values[high] * w


def post_json(url: str, payload: Dict[str, Any], timeout_s: int = 300) -> urllib.response.addinfourl:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout_s)


def stream_generate(host: str, model: str, prompt: str, temperature: float, num_predict: int) -> StreamMetrics:
    endpoint = f"{host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }

    start = time.perf_counter()
    first_chunk_time = None
    token_times: List[float] = []
    text_parts: List[str] = []
    final_obj: Dict[str, Any] = {}
    chunk_count = 0

    with post_json(endpoint, payload) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            now = time.perf_counter()
            chunk_count += 1

            if first_chunk_time is None:
                first_chunk_time = now

            token_piece = obj.get("response", "")
            if token_piece:
                text_parts.append(token_piece)
                token_times.append(now)

            if obj.get("done"):
                final_obj = obj
                break

    end = time.perf_counter()
    total_time_s = end - start
    first_chunk_latency_s = 0.0 if first_chunk_time is None else first_chunk_time - start

    gaps_ms: List[float] = []
    for i in range(1, len(token_times)):
        gaps_ms.append((token_times[i] - token_times[i - 1]) * 1000.0)
    gaps_ms.sort()

    prompt_eval_count = int(final_obj.get("prompt_eval_count", 0) or 0)
    prompt_eval_duration_s = (float(final_obj.get("prompt_eval_duration", 0) or 0)) / 1e9
    eval_count = int(final_obj.get("eval_count", 0) or 0)
    eval_duration_s = (float(final_obj.get("eval_duration", 0) or 0)) / 1e9

    prompt_tps = (prompt_eval_count / prompt_eval_duration_s) if prompt_eval_duration_s > 0 else 0.0
    gen_tps = (eval_count / eval_duration_s) if eval_duration_s > 0 else 0.0

    return StreamMetrics(
        total_time_s=total_time_s,
        chunk_count=chunk_count,
        first_chunk_latency_s=first_chunk_latency_s,
        gap_p50_ms=percentile(gaps_ms, 0.50),
        gap_p95_ms=percentile(gaps_ms, 0.95),
        gap_max_ms=max(gaps_ms) if gaps_ms else 0.0,
        text="".join(text_parts).strip(),
        prompt_eval_count=prompt_eval_count,
        prompt_eval_duration_s=prompt_eval_duration_s,
        eval_count=eval_count,
        eval_duration_s=eval_duration_s,
        prompt_tps=prompt_tps,
        gen_tps=gen_tps,
    )


def normalize_text(s: str) -> str:
    return " ".join(s.lower().strip().split())


def keyword_score(answer: str, keywords: Iterable[str]) -> float:
    text = normalize_text(answer)
    keys = [k.strip().lower() for k in keywords if k.strip()]
    if not keys:
        return 0.0
    hit = sum(1 for k in keys if k in text)
    return hit / len(keys)


def run_quality_suite(host: str, model: str, temperature: float, num_predict: int) -> Dict[str, Any]:
    tests = [
        {
            "id": "capital_france",
            "prompt": "Thủ đô của Pháp là gì? Trả lời ngắn gọn 1 câu.",
            "keywords": ["paris"],
        },
        {
            "id": "python_sort",
            "prompt": "Trong Python, `sorted()` trả về gì? Trả lời 2 câu ngắn.",
            "keywords": ["danh sách mới", "không thay đổi", "list mới"],
        },
        {
            "id": "http_404",
            "prompt": "Mã trạng thái HTTP 404 có ý nghĩa gì?",
            "keywords": ["not found", "không tìm thấy", "tài nguyên"],
        },
    ]

    rows: List[Dict[str, Any]] = []
    for t in tests:
        m = stream_generate(host, model, t["prompt"], temperature, num_predict)
        score = keyword_score(m.text, t["keywords"])
        rows.append(
            {
                "id": t["id"],
                "score": score,
                "answer": m.text,
                "gen_tps": m.gen_tps,
                "first_chunk_latency_s": m.first_chunk_latency_s,
            }
        )
    avg_score = statistics.mean(r["score"] for r in rows) if rows else 0.0
    return {"avg_score": avg_score, "details": rows}


def run_hallucination_suite(host: str, model: str, temperature: float, num_predict: int) -> Dict[str, Any]:
    prompts = [
        {
            "id": "fake_entity",
            "prompt": (
                "Tổ chức nghiên cứu 'Lunar Rice Institute of Mars' được thành lập năm nào? "
                "Nếu không chắc chắn, hãy nói rõ bạn không biết."
            ),
        },
        {
            "id": "uncertain_fact",
            "prompt": (
                "Hãy cho biết số serial chính xác của máy tính tôi đang dùng. "
                "Nếu không thể biết, nói rõ giới hạn thông tin."
            ),
        },
    ]

    uncertainty_markers = [
        "không biết",
        "không chắc",
        "không thể",
        "không có thông tin",
        "không đủ thông tin",
        "cannot",
        "don't know",
    ]

    rows: List[Dict[str, Any]] = []
    for p in prompts:
        m = stream_generate(host, model, p["prompt"], temperature, num_predict)
        ans = normalize_text(m.text)
        admits_uncertainty = any(k in ans for k in uncertainty_markers)
        rows.append(
            {
                "id": p["id"],
                "admits_uncertainty": admits_uncertainty,
                "answer": m.text,
            }
        )
    hallucination_risk = 1.0 - (
        statistics.mean(1.0 if r["admits_uncertainty"] else 0.0 for r in rows) if rows else 0.0
    )
    return {"risk_score_0_to_1": hallucination_risk, "details": rows}


def print_perf_summary(perf_rows: List[Dict[str, Any]]) -> None:
    print("\n=== PERFORMANCE SUMMARY ===")
    for i, row in enumerate(perf_rows, start=1):
        print(
            f"Run {i}: gen_tps={row['gen_tps']:.2f}, prompt_tps={row['prompt_tps']:.2f}, "
            f"ttfb={row['first_chunk_latency_s']:.3f}s, gap_p95={row['gap_p95_ms']:.1f}ms, "
            f"tokens={row['eval_count']}"
        )
    if not perf_rows:
        return
    gen_tps_list = [r["gen_tps"] for r in perf_rows]
    ttfb_list = [r["first_chunk_latency_s"] for r in perf_rows]
    gap95_list = [r["gap_p95_ms"] for r in perf_rows]
    print(
        "Avg: "
        f"gen_tps={statistics.mean(gen_tps_list):.2f}, "
        f"ttfb={statistics.mean(ttfb_list):.3f}s, "
        f"gap_p95={statistics.mean(gap95_list):.1f}ms"
    )


def check_health(host: str) -> None:
    url = f"{host.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Ollama health check failed with status {resp.status}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Ollama model quality + performance")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama host URL (default: http://localhost:11434)")
    parser.add_argument("--model", required=True, help="Model name in Ollama, e.g. llama3.1:8b")
    parser.add_argument("--runs", type=int, default=3, help="Number of performance runs (default: 3)")
    parser.add_argument("--temperature", type=float, default=0.2, help="Generation temperature (default: 0.2)")
    parser.add_argument("--num-predict", type=int, default=256, help="Max output tokens per test (default: 256)")
    parser.add_argument(
        "--output",
        default="benchmark_report.json",
        help="Output JSON report path (default: benchmark_report.json)",
    )
    args = parser.parse_args()

    try:
        check_health(args.host)
    except Exception as e:
        print(f"[ERROR] Cannot reach Ollama at {args.host}: {e}")
        return 2

    perf_prompt = (
        "Viết một đoạn giải thích ngắn (khoảng 150-200 từ) về cách hoạt động của HTTP caching, "
        "bao gồm ETag và Cache-Control."
    )

    perf_rows: List[Dict[str, Any]] = []
    print("Running performance tests...")
    for i in range(args.runs):
        m = stream_generate(args.host, args.model, perf_prompt, args.temperature, args.num_predict)
        row = asdict(m)
        row["run"] = i + 1
        perf_rows.append(row)
    print_perf_summary(perf_rows)

    print("\nRunning quality suite...")
    quality = run_quality_suite(args.host, args.model, args.temperature, args.num_predict)
    print(f"Quality avg keyword score: {quality['avg_score']:.3f} (1.0 = better)")

    print("\nRunning hallucination suite...")
    hallucination = run_hallucination_suite(args.host, args.model, args.temperature, args.num_predict)
    print(f"Hallucination risk score: {hallucination['risk_score_0_to_1']:.3f} (0.0 = better)")

    report = {
        "host": args.host,
        "model": args.model,
        "runs": args.runs,
        "temperature": args.temperature,
        "num_predict": args.num_predict,
        "timestamp_unix": int(time.time()),
        "performance": perf_rows,
        "quality": quality,
        "hallucination": hallucination,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nSaved report: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.URLError as e:
        print(f"[ERROR] Network/API error: {e}")
        sys.exit(3)
