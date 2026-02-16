"""Batch evaluation for one center using progressive agent."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from ..agent import ProgressiveReasoningAgent
from ..config import RUNS_DIR, ProgressiveConfig
from ..core.dataset import load_all_cases


def _normalize_center(center: str) -> str:
    c = (center or "").strip().lower()
    mapping = {
        "a": "center_a",
        "b": "center_b",
        "center_a": "center_a",
        "center_b": "center_b",
    }
    return mapping.get(c, c)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch test for one center")
    parser.add_argument("--center", default="B", help="A/B/center_a/center_b")
    parser.add_argument("--model", default="gemini_3_flash", choices=["gemini_3_flash", "gemini_3_pro"])
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--max-slices-per-round", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=2200)
    parser.add_argument("--limit", type=int, default=0, help="0 means all")
    parser.add_argument("--llm-backend", default="openrouter", choices=["openrouter", "replay"])
    parser.add_argument("--replay-path", default="", help="JSON/JSONL file for replay backend")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    center = _normalize_center(args.center)
    all_cases = [c for c in load_all_cases() if c.center.strip().lower() == center]
    all_cases.sort(key=lambda x: x.case_id)

    if args.limit > 0:
        all_cases = all_cases[: args.limit]

    if not all_cases:
        raise RuntimeError(f"No cases found for center={center}")

    config = ProgressiveConfig(
        model_choice=args.model,
        max_rounds=args.max_rounds,
        max_slices_per_round=args.max_slices_per_round,
        confidence_threshold=args.tau,
        max_tokens=args.max_tokens,
        llm_backend=args.llm_backend,
        replay_path=args.replay_path,
        seed=args.seed,
    )
    agent = ProgressiveReasoningAgent(config)

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = RUNS_DIR / "batch" / f"center_{center}_{batch_id}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    success = 0
    failed = 0
    y_true: List[str] = []
    y_pred: List[str] = []

    for idx, case in enumerate(all_cases, 1):
        print(f"[{idx}/{len(all_cases)}] case={case.case_id} center={case.center}", flush=True)
        try:
            out = agent.run_case(case.case_id)
            diag = out.get("diagnosis", {})
            pred = diag.get("diagnosis", "")
            gt = out.get("case", {}).get("gt_class", "")
            token_usage = out.get("token_usage", {})
            row = {
                "case_id": case.case_id,
                "center": case.center,
                "gt": gt,
                "pred": pred,
                "correct": int(pred == gt),
                "confidence": diag.get("confidence_value", 0),
                "rounds_used": diag.get("rounds_used", 0),
                "total_tokens": token_usage.get("total_tokens", 0),
                "prompt_tokens": token_usage.get("prompt_tokens", 0),
                "completion_tokens": token_usage.get("completion_tokens", 0),
                "run_dir": out.get("artifacts", {}).get("run_dir", ""),
            }
            records.append(row)
            success += 1
            y_true.append(gt)
            y_pred.append(pred)
        except Exception as e:
            failed += 1
            records.append(
                {
                    "case_id": case.case_id,
                    "center": case.center,
                    "gt": case.disease_class,
                    "pred": "",
                    "correct": 0,
                    "confidence": 0,
                    "rounds_used": 0,
                    "total_tokens": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "run_dir": "",
                    "error": str(e),
                }
            )
            print(f"  -> FAILED: {e}", flush=True)

    acc = (sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)) if y_true else 0.0
    per_class = Counter(y_true)
    pred_class = Counter(y_pred)
    token_sum = sum(int(r.get("total_tokens", 0) or 0) for r in records)

    summary = {
        "center": center,
        "model": args.model,
        "params": {
            "T": args.max_rounds,
            "M": args.max_slices_per_round,
            "tau": args.tau,
            "max_tokens": args.max_tokens,
        },
        "n_total": len(all_cases),
        "n_success": success,
        "n_failed": failed,
        "accuracy_on_success": acc,
        "token_total": token_sum,
        "gt_distribution": dict(per_class),
        "pred_distribution": dict(pred_class),
    }

    (batch_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (batch_dir / "records.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print("=" * 88)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {batch_dir}")


if __name__ == "__main__":
    main()
