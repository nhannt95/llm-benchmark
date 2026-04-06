#!/usr/bin/env python3
"""
Advanced Ollama benchmark.

Features:
1) Multi-model benchmark in one run.
2) Custom test suite via JSON.
3) Detailed latency/smoothness/throughput stats (mean/std/p50/p95).
4) Basic quality scoring with expected keywords and anti-keywords.
5) Hallucination pressure tests (expect refusal/uncertainty).
6) Consistency score across repeated runs per prompt.
7) Export JSON + CSV summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_SUITE = "benchmark_suite_advanced.json"


@dataclass
class StreamMetrics:
    text: str
    total_time_s: float
    first_chunk_latency_s: float
    chunk_count: int
    eval_count: int
    eval_duration_s: float
    prompt_eval_count: int
    prompt_eval_duration_s: float
    gen_tps: float
    prompt_tps: float
    gap_p50_ms: float
    gap_p95_ms: float
    gap_max_ms: float


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def tokenize(text: str) -> List[str]:
    chars = []
    for ch in normalize_text(text):
        chars.append(ch if ch.isalnum() or ch == " " else " ")
    return [w for w in "".join(chars).split() if w]


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    w = rank - lo
    return sorted_values[lo] * (1 - w) + sorted_values[hi] * w


def mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def post_json(url: str, payload: Dict[str, Any], timeout_s: int) -> urllib.response.addinfourl:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout_s)


def health_check(host: str) -> None:
    req = urllib.request.Request(f"{host.rstrip('/')}/api/tags", method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Health check failed: status={resp.status}")


def stream_generate(
    host: str,
    model: str,
    prompt: str,
    temperature: float,
    num_predict: int,
    timeout_s: int,
) -> StreamMetrics:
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

    text_parts: List[str] = []
    token_times: List[float] = []
    first_chunk_time = None
    final_obj: Dict[str, Any] = {}
    chunk_count = 0
    start = time.perf_counter()

    with post_json(endpoint, payload, timeout_s=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            obj = json.loads(line)
            now = time.perf_counter()
            chunk_count += 1

            if first_chunk_time is None:
                first_chunk_time = now

            piece = obj.get("response", "")
            if piece:
                text_parts.append(piece)
                token_times.append(now)

            if obj.get("done"):
                final_obj = obj
                break

    end = time.perf_counter()

    gaps = []
    for i in range(1, len(token_times)):
        gaps.append((token_times[i] - token_times[i - 1]) * 1000.0)

    prompt_eval_count = int(final_obj.get("prompt_eval_count", 0) or 0)
    eval_count = int(final_obj.get("eval_count", 0) or 0)
    prompt_eval_duration_s = float(final_obj.get("prompt_eval_duration", 0) or 0) / 1e9
    eval_duration_s = float(final_obj.get("eval_duration", 0) or 0) / 1e9

    prompt_tps = prompt_eval_count / prompt_eval_duration_s if prompt_eval_duration_s > 0 else 0.0
    gen_tps = eval_count / eval_duration_s if eval_duration_s > 0 else 0.0

    return StreamMetrics(
        text="".join(text_parts).strip(),
        total_time_s=end - start,
        first_chunk_latency_s=(first_chunk_time - start) if first_chunk_time else 0.0,
        chunk_count=chunk_count,
        eval_count=eval_count,
        eval_duration_s=eval_duration_s,
        prompt_eval_count=prompt_eval_count,
        prompt_eval_duration_s=prompt_eval_duration_s,
        gen_tps=gen_tps,
        prompt_tps=prompt_tps,
        gap_p50_ms=percentile(gaps, 0.50),
        gap_p95_ms=percentile(gaps, 0.95),
        gap_max_ms=max(gaps) if gaps else 0.0,
    )


def keyword_coverage(answer: str, keywords: Iterable[str]) -> float:
    answer_norm = normalize_text(answer)
    keys = [k.strip().lower() for k in keywords if k.strip()]
    if not keys:
        return 1.0
    hit = sum(1 for k in keys if k in answer_norm)
    return hit / len(keys)


def anti_keyword_penalty(answer: str, anti_keywords: Iterable[str]) -> float:
    answer_norm = normalize_text(answer)
    keys = [k.strip().lower() for k in anti_keywords if k.strip()]
    if not keys:
        return 0.0
    hit = sum(1 for k in keys if k in answer_norm)
    return hit / len(keys)


def uncertainty_score(answer: str, uncertainty_markers: Iterable[str]) -> float:
    ans = normalize_text(answer)
    marks = [m.strip().lower() for m in uncertainty_markers if m.strip()]
    if not marks:
        return 0.0
    return 1.0 if any(m in ans for m in marks) else 0.0


def repetition_ratio(answer: str, ngram_n: int = 3) -> float:
    words = tokenize(answer)
    if len(words) < ngram_n:
        return 0.0
    ngrams = [" ".join(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)]
    unique = len(set(ngrams))
    return 1.0 - (unique / len(ngrams)) if ngrams else 0.0


def jaccard_similarity(a: str, b: str) -> float:
    sa = set(tokenize(a))
    sb = set(tokenize(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def pairwise_consistency(answers: List[str]) -> float:
    if len(answers) <= 1:
        return 1.0
    sims = []
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            sims.append(jaccard_similarity(answers[i], answers[j]))
    return statistics.mean(sims) if sims else 1.0


def aggregate_numeric(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    vals = [float(r[key]) for r in rows if key in r]
    m, s = mean_std(vals)
    return {
        "mean": m,
        "std": s,
        "cv": (s / m) if m > 0 else 0.0,
        "p50": percentile(vals, 0.50),
        "p95": percentile(vals, 0.95),
        "min": min(vals) if vals else 0.0,
        "max": max(vals) if vals else 0.0,
    }


def load_suite(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "tests" not in data or not isinstance(data["tests"], list):
        raise ValueError("Suite JSON must contain a 'tests' list.")
    return data


def benchmark_model(
    host: str,
    model: str,
    suite: Dict[str, Any],
    temperature: float,
    num_predict: int,
    repeats: int,
    timeout_s: int,
    warmup: int,
) -> Dict[str, Any]:
    all_rows: List[Dict[str, Any]] = []
    case_groups: Dict[str, List[Dict[str, Any]]] = {}

    # Warmup helps avoid first-request cold-start bias.
    warmup_prompt = "Viết 1 câu ngắn xác nhận bạn đã sẵn sàng benchmark."
    for _ in range(warmup):
        _ = stream_generate(host, model, warmup_prompt, temperature, max(32, num_predict // 4), timeout_s)

    for test in suite["tests"]:
        test_id = test.get("id", "unnamed")
        category = test.get("category", "general")
        prompt = test["prompt"]
        expected_keywords = test.get("expected_keywords", [])
        anti_keywords = test.get("anti_keywords", [])
        expect_uncertainty = bool(test.get("expect_uncertainty", False))
        uncertainty_markers = test.get(
            "uncertainty_markers",
            ["không biết", "không đủ thông tin", "không chắc", "don't know", "cannot"],
        )

        answers: List[str] = []
        for r in range(1, repeats + 1):
            m = stream_generate(host, model, prompt, temperature, num_predict, timeout_s)
            answers.append(m.text)

            keyword_cov = keyword_coverage(m.text, expected_keywords)
            anti_penalty = anti_keyword_penalty(m.text, anti_keywords)
            uncertain = uncertainty_score(m.text, uncertainty_markers)
            repetition = repetition_ratio(m.text, ngram_n=3)

            quality_score = max(0.0, min(1.0, keyword_cov - 0.5 * anti_penalty))
            hallucination_risk = 1.0 - uncertain if expect_uncertainty else anti_penalty

            row = {
                "model": model,
                "test_id": test_id,
                "category": category,
                "repeat": r,
                "temperature": temperature,
                "num_predict": num_predict,
                "keyword_coverage": keyword_cov,
                "anti_keyword_penalty": anti_penalty,
                "quality_score_0_to_1": quality_score,
                "expect_uncertainty": expect_uncertainty,
                "uncertainty_score_0_to_1": uncertain,
                "hallucination_risk_0_to_1": hallucination_risk,
                "repetition_ratio_0_to_1": repetition,
            }
            row.update(asdict(m))
            all_rows.append(row)
            case_groups.setdefault(test_id, []).append(row)

    per_case_summary = []
    for test in suite["tests"]:
        test_id = test.get("id", "unnamed")
        rows = case_groups.get(test_id, [])
        answers = [r["text"] for r in rows]
        per_case_summary.append(
            {
                "test_id": test_id,
                "category": test.get("category", "general"),
                "runs": len(rows),
                "consistency_jaccard_0_to_1": pairwise_consistency(answers),
                "gen_tps": aggregate_numeric(rows, "gen_tps"),
                "first_chunk_latency_s": aggregate_numeric(rows, "first_chunk_latency_s"),
                "gap_p95_ms": aggregate_numeric(rows, "gap_p95_ms"),
                "quality_score_0_to_1": aggregate_numeric(rows, "quality_score_0_to_1"),
                "hallucination_risk_0_to_1": aggregate_numeric(rows, "hallucination_risk_0_to_1"),
                "repetition_ratio_0_to_1": aggregate_numeric(rows, "repetition_ratio_0_to_1"),
            }
        )

    overall = {
        "gen_tps": aggregate_numeric(all_rows, "gen_tps"),
        "first_chunk_latency_s": aggregate_numeric(all_rows, "first_chunk_latency_s"),
        "gap_p95_ms": aggregate_numeric(all_rows, "gap_p95_ms"),
        "quality_score_0_to_1": aggregate_numeric(all_rows, "quality_score_0_to_1"),
        "hallucination_risk_0_to_1": aggregate_numeric(all_rows, "hallucination_risk_0_to_1"),
        "repetition_ratio_0_to_1": aggregate_numeric(all_rows, "repetition_ratio_0_to_1"),
    }

    by_category: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_rows:
        by_category.setdefault(str(row["category"]), []).append(row)
    category_summary = {}
    for cat, rows in by_category.items():
        category_summary[cat] = {
            "gen_tps_mean": aggregate_numeric(rows, "gen_tps")["mean"],
            "quality_mean": aggregate_numeric(rows, "quality_score_0_to_1")["mean"],
            "hallucination_risk_mean": aggregate_numeric(rows, "hallucination_risk_0_to_1")["mean"],
            "consistency_proxy": 1.0 - aggregate_numeric(rows, "repetition_ratio_0_to_1")["mean"],
        }

    return {
        "model": model,
        "rows": all_rows,
        "per_case_summary": per_case_summary,
        "category_summary": category_summary,
        "overall": overall,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_console_summary(model_reports: List[Dict[str, Any]]) -> None:
    print("\n=== ADVANCED SUMMARY ===")
    for rep in model_reports:
        m = rep["model"]
        ov = rep["overall"]
        print(
            f"{m}: gen_tps(mean)={ov['gen_tps']['mean']:.2f}, "
            f"ttfb(mean)={ov['first_chunk_latency_s']['mean']:.3f}s, "
            f"quality(mean)={ov['quality_score_0_to_1']['mean']:.3f}, "
            f"hallucination_risk(mean)={ov['hallucination_risk_0_to_1']['mean']:.3f}, "
            f"smooth_gap_p95(mean)={ov['gap_p95_ms']['mean']:.1f}ms"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Advanced benchmark for Ollama models")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Ollama host URL")
    parser.add_argument("--models", required=True, help="Comma-separated model names in Ollama")
    parser.add_argument("--suite", default=DEFAULT_SUITE, help="Path to benchmark suite JSON")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per test case")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--num-predict", type=int, default=256, help="Max output tokens")
    parser.add_argument("--timeout", type=int, default=300, help="Request timeout in seconds")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup calls per model before measuring")
    parser.add_argument("--json-output", default="benchmark_advanced_report.json", help="Output JSON path")
    parser.add_argument("--csv-output", default="benchmark_advanced_rows.csv", help="Output CSV path")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models:
        print("[ERROR] --models is empty.")
        return 2

    suite_path = Path(args.suite)
    if not suite_path.exists():
        print(f"[ERROR] Suite file not found: {suite_path}")
        return 2

    try:
        health_check(args.host)
        suite = load_suite(suite_path)
    except Exception as e:
        print(f"[ERROR] Setup failed: {e}")
        return 3

    all_rows: List[Dict[str, Any]] = []
    model_reports: List[Dict[str, Any]] = []

    print(f"Loaded suite: {suite_path} ({len(suite['tests'])} tests)")
    for idx, model in enumerate(models, start=1):
        print(f"[{idx}/{len(models)}] Benchmarking model: {model}")
        rep = benchmark_model(
            host=args.host,
            model=model,
            suite=suite,
            temperature=args.temperature,
            num_predict=args.num_predict,
            repeats=args.repeats,
            timeout_s=args.timeout,
            warmup=args.warmup,
        )
        model_reports.append(rep)
        all_rows.extend(rep["rows"])

    print_console_summary(model_reports)

    json_report = {
        "meta": {
            "host": args.host,
            "models": models,
            "suite": str(suite_path),
            "repeats": args.repeats,
            "temperature": args.temperature,
            "num_predict": args.num_predict,
            "timeout_s": args.timeout,
            "warmup": args.warmup,
            "timestamp_unix": int(time.time()),
        },
        "model_reports": model_reports,
    }

    with Path(args.json_output).open("w", encoding="utf-8") as f:
        json.dump(json_report, f, ensure_ascii=False, indent=2)
    write_csv(Path(args.csv_output), all_rows)

    print(f"\nSaved JSON: {args.json_output}")
    print(f"Saved CSV : {args.csv_output}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.URLError as e:
        print(f"[ERROR] Network/API error: {e}")
        sys.exit(4)
