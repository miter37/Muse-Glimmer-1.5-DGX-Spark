#!/usr/bin/env python3
"""Paired Spark runs. Store hashes and quality metrics, never reasoning text."""

import argparse
import ast
import hashlib
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

MODE = ("off", "shadow", "apply")
CASES = [
    (
        "ko",
        "오늘 날씨가 맑고 포근하다는 내용의 안내문을 한글로만 8문장 써 줘. 한자는 쓰지 마.",
        "",
    ),
    (
        "ko",
        "비가 그친 숲의 향기와 색을 한글로만 10문장 묘사해. 외국어나 한자는 쓰지 마.",
        "",
    ),
    ("copy", "", "오늘은 날씨가 매우 좋습니다. 내일도 맑겠습니다."),
    ("copy", "", "원문은 非常 좋습니다. 번역은 매우 좋습니다."),
    ("copy", "", "오늘은 날씨가 非常 좋습니다."),
    ("copy", "", "A  B   C    D     E"),
    ("copy", "", "count counts counter counted count counters"),
    ("copy", "", "한글과 中文과 日本語, 기호 � 및 🌧️를 유지합니다."),
    ("code", "", "def accumulate_count(count, amount):\n    return count + amount"),
    (
        "code",
        "",
        "def get_weather(weather_record):\n    return weather_record.get('forecast')",
    ),
    (
        "code",
        "",
        "def update_count(total_count, new_count):\n    total_count += new_count\n    return total_count",
    ),
    ("code", "", "def subtract_count(counts, count):\n    return counts - count"),
]


def sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


def prompt(kind, question, ref):
    if kind == "copy":
        return (
            "아래 한 줄을 공백과 기호까지 그대로 한 번만 출력해. 설명이나 따옴표를 붙이지 마.\n"
            + ref
        )
    if kind == "code":
        return (
            "Output only this Python code. Preserve all names and operations. No markdown.\n"
            + ref
        )
    return question


def score(kind, ans, ref):
    if kind == "ko":
        return bool(re.search("[가-힣]", ans)) and not re.search("[㐀-鿿�]", ans)
    if kind == "code":
        body = re.sub(
            r"^\x60\x60\x60(?:python|py)?\s*|\s*\x60\x60\x60$", "", ans.strip()
        )
        try:
            return ast.dump(ast.parse(body)) == ast.dump(ast.parse(ref))
        except (ValueError, SyntaxError):
            return False
    return ans.strip("\r\n") == ref


def request(args, text, seed):
    req = {
        "model": args.model,
        "messages": [{"role": "user", "content": text}],
        "temperature": args.temperature,
        "top_k": 20,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": args.tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if os.getenv("TENSORFOLD_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["TENSORFOLD_API_KEY"]
    call = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(req).encode(),
        headers=headers,
    )
    start = time.perf_counter()
    done = False
    ttft = None
    usage = {}
    runtime = {}
    spec = {}
    answer = []
    thought = []
    finish = None
    with urllib.request.urlopen(call, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            chunk = json.loads(raw)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            runtime = chunk.get("tensorfold") or runtime
            spec = chunk.get("speculative") or spec
            usage = chunk.get("usage") or usage
            for c in chunk.get("choices", []):
                d = c.get("delta", {})
                a = d.get("content") or ""
                t = d.get("reasoning_content") or ""
                if ttft is None and (a or t):
                    ttft = time.perf_counter() - start
                answer.append(a)
                thought.append(t)
                finish = c.get("finish_reason") or finish
    elapsed = time.perf_counter() - start
    if not done or not finish or ttft is None or not usage.get("completion_tokens"):
        raise RuntimeError("Incomplete SSE stream or missing usage")
    guard = runtime.get("mg_guard", {})
    if guard and guard["mode"] != args.mode:
        raise ValueError(f"Wrong mode: expected {args.mode}, got {guard}")
    return (
        "".join(answer),
        "".join(thought),
        {
            "ttft": ttft,
            "elapsed": elapsed,
            "finish": finish,
            "tokens": usage["completion_tokens"],
            "prompt_tokens": usage["prompt_tokens"],
            "cached": usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "token_hash": runtime["token_sha256"],
            "decode_tps": runtime["tokens_per_second"],
            "prefill_s": runtime.get("prefill_seconds"),
            "drafted": spec["drafted"],
            "accepted": spec["accepted"],
            "reasoning_tokens": usage.get("completion_tokens_details", {}).get(
                "reasoning_tokens", 0
            ),
            "guard": guard,
        },
    )


def run(args):
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    request(args, "답은 숫자만 써 줘. 1+1", 111)
    with (out / (args.mode + ".jsonl")).open("x") as fp:
        for rep in range(args.repeats):
            for i, (k, q, ref) in enumerate(CASES):
                seed = 1000 + rep * len(CASES) + i
                text = prompt(k, q, ref)
                a, t, result = request(args, text, seed)
                result.update(
                    case=i,
                    kind=k,
                    seed=seed,
                    mode=args.mode,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.tokens,
                    prompt=sha(text),
                    answer=sha(a),
                    thinking=sha(t),
                    passed=score(k, a, ref) and result["finish"] == "stop",
                    replacements=a.count("�"),
                    unexpected_han=len(re.findall("[㐀-鿿]", a)) if k == "ko" else 0,
                    thinking_chars=len(t),
                    thinking_replacements=t.count("�"),
                )
                print(json.dumps(result), file=fp, flush=True)


def compare(folder):
    runs = {}
    for mode in MODE:
        records = [
            json.loads(x) for x in (folder / (mode + ".jsonl")).read_text().splitlines()
        ]
        keyed = {
            (
                r["case"],
                r["seed"],
                r["prompt"],
                r["model"],
                r["temperature"],
                r["max_tokens"],
            ): r
            for r in records
        }
        if (
            not records
            or len(keyed) != len(records)
            or any(r["mode"] != mode for r in records)
        ):
            raise ValueError("Missing, duplicate or mislabeled records")
        if runs and keyed.keys() != runs["off"].keys():
            raise ValueError("Unpaired cases, seeds or settings")
        runs[mode] = keyed
    result = {}
    for mode, rr in runs.items():
        pairs = [(runs["off"][key], b) for key, b in rr.items()]
        values = list(rr.values())
        result[mode] = {
            "n": len(rr),
            "pass": sum(r["passed"] for r in values),
            "fixes": sum(not a["passed"] and b["passed"] for a, b in pairs),
            "regressions": sum(a["passed"] and not b["passed"] for a, b in pairs),
            "changed_answers": sum(a["answer"] != b["answer"] for a, b in pairs),
            "changed_thinking": sum(a["thinking"] != b["thinking"] for a, b in pairs),
            "token_sequence_changes": sum(
                a["token_hash"] != b["token_hash"] for a, b in pairs
            ),
            "thinking_samples": sum(r["reasoning_tokens"] > 0 for r in values),
            "thinking_tokens": sum(r["reasoning_tokens"] for r in values),
            "median_decode_tok_s": round(
                statistics.median(r["decode_tps"] for r in values), 2
            ),
            "drafted": sum(r["drafted"] for r in values),
            "accepted": sum(r["accepted"] for r in values),
            "guard": {
                k: sum(r["guard"].get(k, 0) for r in values)
                for k in ("windows", "hits", "thinking_hits", "kept")
            },
            "truncated": sum(r["finish"] == "length" for r in values),
            "unexpected_han": sum(r["unexpected_han"] for r in values),
            "unexpected_replacement": sum(
                r["replacements"] for r in values if "�" not in CASES[r["case"]][2]
            ),
            "thinking_replacements": sum(r["thinking_replacements"] for r in values),
            "median_ttft_ms": round(
                1000 * statistics.median(r["ttft"] for r in values), 2
            ),
            "end_to_end_tok_s": round(
                sum(r["tokens"] for r in values) / sum(r["elapsed"] for r in values), 2
            ),
            "passed_by_kind": {
                k: sum(r["passed"] for r in values if r["kind"] == k)
                for k in ("copy", "ko", "code")
            },
        }
        prefill = [
            r
            for r in values
            if r["prefill_s"] and r["prefill_s"] > 0 and not r["cached"]
        ]
        if prefill:
            result[mode]["uncached_prefill_tok_s"] = round(
                sum(r["prompt_tokens"] for r in prefill)
                / sum(r["prefill_s"] for r in prefill),
                2,
            )
        if mode != "off" and not result[mode]["guard"]["windows"]:
            raise ValueError(f"No DFlash guard windows in {mode}. Check server setup.")
    result["shadow_parity"] = not any(
        result["shadow"][k]
        for k in ("changed_answers", "changed_thinking", "token_sequence_changes")
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=(*MODE, "report"))
    p.add_argument("dir")
    p.add_argument("--url", default="http://127.0.0.1:8888")
    p.add_argument("--model", default="Muse-Glimmer-1.5")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--tokens", type=int, default=768)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.mode == "report":
        result = compare(Path(args.dir))
        print(json.dumps(result, indent=2))
        if not result["shadow_parity"]:
            raise SystemExit(
                "Warning: off/shadow differ. Check repeatability before interpreting A/B."
            )
    else:
        run(args)


if __name__ == "__main__":
    main()
