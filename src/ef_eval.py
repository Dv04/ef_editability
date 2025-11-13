"""Utilities to compute Editability–Faithfulness metrics from experiment logs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple


def load_ef_log(path: str) -> List[Dict]:
    records: List[Dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_flip_rates(records: List[Dict]) -> Dict[str, float]:
    target_changes = []
    control_changes = []
    for record in records:
        orig_answer = record.get("orig_answer")
        tgt = record.get("post_edit_answer_target")
        ctrl = record.get("post_edit_answer_control")
        if tgt is not None and orig_answer is not None:
            target_changes.append(float(tgt != orig_answer))
        if ctrl is not None and orig_answer is not None:
            control_changes.append(float(ctrl != orig_answer))
    flip_tgt = sum(target_changes) / len(target_changes) if target_changes else 0.0
    flip_ctrl = sum(control_changes) / len(control_changes) if control_changes else 0.0
    return {
        "flip_target": flip_tgt,
        "flip_control": flip_ctrl,
        "ef": flip_tgt - flip_ctrl,
        "n_target": len(target_changes),
        "n_control": len(control_changes),
    }


def bootstrap_ci(values: List[float], num_samples: int = 1000, alpha: float = 0.05) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    estimates = []
    for _ in range(num_samples):
        sample = [random.choice(values) for _ in values]
        estimates.append(sum(sample) / len(sample))
    estimates.sort()
    lower_idx = int((alpha / 2) * len(estimates))
    upper_idx = int((1 - alpha / 2) * len(estimates))
    upper_idx = min(upper_idx, len(estimates) - 1)
    return estimates[lower_idx], estimates[upper_idx]


def summarize_ef(log_path: str) -> Dict[str, float]:
    records = load_ef_log(log_path)
    flip_stats = compute_flip_rates(records)
    flip_target_vals = [
        float(rec.get("post_edit_answer_target") != rec.get("orig_answer"))
        for rec in records
        if rec.get("post_edit_answer_target") is not None and rec.get("orig_answer") is not None
    ]
    flip_control_vals = [
        float(rec.get("post_edit_answer_control") != rec.get("orig_answer"))
        for rec in records
        if rec.get("post_edit_answer_control") is not None and rec.get("orig_answer") is not None
    ]
    flip_stats["flip_target_ci"] = bootstrap_ci(flip_target_vals)
    flip_stats["flip_control_ci"] = bootstrap_ci(flip_control_vals)
    flip_stats["ef_ci"] = (
        flip_stats["flip_target_ci"][0] - flip_stats["flip_control_ci"][1],
        flip_stats["flip_target_ci"][1] - flip_stats["flip_control_ci"][0],
    )
    return flip_stats


def _pretty_print(stats: Dict[str, float]):
    def pct(x):
        return f"{100 * x:.1f}%"

    print(f"Flip target: {pct(stats['flip_target'])} 95% CI {tuple(map(pct, stats['flip_target_ci']))}")
    print(f"Flip control: {pct(stats['flip_control'])} 95% CI {tuple(map(pct, stats['flip_control_ci']))}")
    print(f"EF: {pct(stats['ef'])} 95% approx CI {tuple(map(pct, stats['ef_ci']))}")


def main():
    parser = argparse.ArgumentParser(description="Summarize EF logs.")
    parser.add_argument("log_path", type=str, help="Path to EF JSONL log.")
    args = parser.parse_args()
    stats = summarize_ef(args.log_path)
    _pretty_print(stats)


if __name__ == "__main__":
    main()
