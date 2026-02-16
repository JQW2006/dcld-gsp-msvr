"""CLI for running one case with progressive reasoning agent."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ..agent import ProgressiveReasoningAgent
from ..config import DEFAULT_MODEL, ProgressiveConfig, SUPPORTED_MODELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dcld-gsp-msvr on one case_id")
    parser.add_argument("--case-id", required=True, help="case id, e.g. case0001")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=list(SUPPORTED_MODELS.keys()),
        help="OpenRouter model choice",
    )
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--max-slices-per-round", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--llm-backend", default="openrouter", choices=["openrouter", "replay"])
    parser.add_argument("--replay-path", default="", help="JSON/JSONL file for replay backend")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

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
    result = agent.run_case(args.case_id)

    print("=" * 80)
    print(f"Case: {result['case']['case_id']}  GT: {result['case']['gt_class']}")
    print(f"Pred: {result['diagnosis']['diagnosis']}  Confidence: {result['diagnosis']['confidence_value']:.3f}")
    print(f"Rounds: {result['diagnosis']['rounds_used']}  EarlyStop: {result['diagnosis']['stopped_by_threshold']}")
    if "token_usage" in result:
        print(
            "Tokens:",
            f"prompt={result['token_usage'].get('prompt_tokens', 0)}",
            f"completion={result['token_usage'].get('completion_tokens', 0)}",
            f"total={result['token_usage'].get('total_tokens', 0)}",
            f"calls={result['token_usage'].get('calls', 0)}",
        )
    print(f"Output: {result['artifacts']['run_dir']}")
    print("=" * 80)
    print(json.dumps(result["diagnosis"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
