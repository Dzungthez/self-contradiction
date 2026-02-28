#!/usr/bin/env python3
"""Step 5: Visualize contradiction analysis results.

Generates:
1. Contradiction heatmap per rollout (step x step matrix)
2. Box plot: contradiction count by correct vs incorrect rollouts
3. Bar chart: contradiction frequency by step position
4. Histogram: distance distribution |j - i| for contradicting pairs
5. Per-question summary: contradiction rate across questions
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

import config
from src.data_utils import load_jsonl


def plot_heatmap(rollout: dict, out_dir: Path, max_heatmaps: int = 20):
    """Contradiction heatmap for a single rollout.

    Steps involved in at least one contradiction get red tick labels
    and a red side-bar indicator.
    """
    steps = rollout["steps"]
    n = len(steps)
    if n < 2:
        return

    # Identify which steps participate in any contradiction
    contra_steps: set[int] = set()
    matrix = np.zeros((n, n), dtype=float)
    for i, j in rollout["contradicting_pairs"]:
        if i < n and j < n:
            matrix[i][j] = 1.0
            matrix[j][i] = 1.0
            contra_steps.add(i)
            contra_steps.add(j)

    fig, ax = plt.subplots(figsize=(max(6, n * 0.4), max(5, n * 0.35)))
    sns.heatmap(
        matrix, ax=ax, cmap="Reds", vmin=0, vmax=1,
        xticklabels=range(n), yticklabels=range(n),
        cbar_kws={"label": "Contradiction"},
        square=True, linewidths=0.5,
    )

    # Color tick labels: red for contradicting steps, grey for normal
    for idx, label in enumerate(ax.get_xticklabels()):
        if idx in contra_steps:
            label.set_color("#e74c3c")
            label.set_fontweight("bold")
        else:
            label.set_color("#666666")
    for idx, label in enumerate(ax.get_yticklabels()):
        if idx in contra_steps:
            label.set_color("#e74c3c")
            label.set_fontweight("bold")
        else:
            label.set_color("#666666")

    # Draw coloured side-bar: red = contradicting step, blue = normal
    for k in range(n):
        color = "#e74c3c" if k in contra_steps else "#3498db"
        # left bar (y-axis)
        ax.add_patch(plt.Rectangle((-0.6, k), 0.4, 1, color=color, clip_on=False))
        # top bar (x-axis)
        ax.add_patch(plt.Rectangle((k, -0.6), 1, 0.4, color=color, clip_on=False))

    score_label = "Correct" if rollout["score"] == 1.0 else "Incorrect"
    ax.set_title(f"Rollout {rollout['rollout_id']} ({score_label}) — {rollout['num_contradictions']} contradictions")
    ax.set_xlabel("Step j")
    ax.set_ylabel("Step i")
    plt.tight_layout()
    plt.savefig(out_dir / f"heatmap_{rollout['rollout_id']}.pdf", dpi=150)
    plt.close()


def plot_boxplot(results: list[dict], out_dir: Path):
    """Box plot: contradiction count by correct vs incorrect."""
    correct_counts = [r["num_contradictions"] for r in results if r["score"] == 1.0]
    incorrect_counts = [r["num_contradictions"] for r in results if r["score"] == 0.0]

    if not correct_counts and not incorrect_counts:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    data = []
    labels = []
    if correct_counts:
        data.append(correct_counts)
        labels.append(f"Correct (n={len(correct_counts)})")
    if incorrect_counts:
        data.append(incorrect_counts)
        labels.append(f"Incorrect (n={len(incorrect_counts)})")

    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    colors = ["#2ecc71", "#e74c3c"]
    for patch, color in zip(bp["boxes"], colors[:len(data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel("Number of Contradictions")
    ax.set_title("Contradiction Count: Correct vs Incorrect Rollouts")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "boxplot_correct_vs_incorrect.pdf", dpi=150)
    plt.close()


def plot_step_position_bar(details: list[dict], out_dir: Path):
    """Bar chart: contradiction frequency by step position."""
    if not details:
        return

    step_counts = defaultdict(int)
    for d in details:
        step_counts[d["step_i_idx"]] += 1
        step_counts[d["step_j_idx"]] += 1

    if not step_counts:
        return

    max_step = max(step_counts.keys())
    positions = list(range(max_step + 1))
    counts = [step_counts.get(p, 0) for p in positions]

    # Color bars: red for steps with contradictions, light grey for zero
    bar_colors = ["#e74c3c" if c > 0 else "#cccccc" for c in counts]

    fig, ax = plt.subplots(figsize=(max(8, len(positions) * 0.3), 6))
    ax.bar(positions, counts, color=bar_colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Step Position")
    ax.set_ylabel("Contradiction Frequency")
    ax.set_title("Contradiction Frequency by Step Position")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "step_position_frequency.pdf", dpi=150)
    plt.close()


def plot_distance_histogram(details: list[dict], out_dir: Path):
    """Histogram of |j - i| distances for contradicting pairs."""
    if not details:
        return

    distances = [abs(d["step_j_idx"] - d["step_i_idx"]) for d in details]

    fig, ax = plt.subplots(figsize=(8, 6))
    max_d = max(distances) if distances else 1
    bins = range(1, max_d + 2)
    ax.hist(distances, bins=bins, color="#9b59b6", alpha=0.7, edgecolor="black", linewidth=0.5, align="left")
    ax.set_xlabel("Step Distance |j - i|")
    ax.set_ylabel("Count")
    ax.set_title("Distance Distribution of Contradicting Step Pairs")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "distance_histogram.pdf", dpi=150)
    plt.close()


def plot_per_question_summary(results: list[dict], out_dir: Path):
    """Per-question contradiction rate."""
    question_stats: dict[int, dict] = defaultdict(lambda: {"total": 0, "with_contra": 0, "total_contra": 0})

    for r in results:
        qid = r["question_id"]
        question_stats[qid]["total"] += 1
        if r["num_contradictions"] > 0:
            question_stats[qid]["with_contra"] += 1
        question_stats[qid]["total_contra"] += r["num_contradictions"]

    if not question_stats:
        return

    qids = sorted(question_stats.keys())
    rates = [question_stats[q]["with_contra"] / question_stats[q]["total"] for q in qids]
    avg_contras = [question_stats[q]["total_contra"] / question_stats[q]["total"] for q in qids]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10, len(qids) * 0.4), 10))

    ax1.bar(range(len(qids)), rates, color="#e67e22", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax1.set_xlabel("Question ID")
    ax1.set_ylabel("Fraction of Rollouts with Contradiction")
    ax1.set_title("Contradiction Rate per Question")
    ax1.set_xticks(range(len(qids)))
    ax1.set_xticklabels(qids, rotation=90, fontsize=6)
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(range(len(qids)), avg_contras, color="#1abc9c", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax2.set_xlabel("Question ID")
    ax2.set_ylabel("Avg Contradictions per Rollout")
    ax2.set_title("Average Contradictions per Question")
    ax2.set_xticks(range(len(qids)))
    ax2.set_xticklabels(qids, rotation=90, fontsize=6)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "per_question_summary.pdf", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize contradiction analysis results.")
    parser.add_argument("--results_dir", default=config.RESULTS_DIR)
    parser.add_argument("--output_dir", default=config.VIZ_DIR)
    parser.add_argument("--max_heatmaps", type=int, default=20,
                        help="Max number of per-rollout heatmaps to generate.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = load_jsonl(str(Path(args.results_dir) / "results.jsonl"))
    details = load_jsonl(str(Path(args.results_dir) / "contradiction_details.jsonl"))
    print(f"Loaded {len(results)} results, {len(details)} contradiction details")

    # 1. Heatmaps for rollouts with contradictions (up to max_heatmaps)
    heatmap_dir = out_dir / "heatmaps"
    heatmap_dir.mkdir(exist_ok=True)
    rollouts_with_contra = [r for r in results if r["num_contradictions"] > 0]
    for r in rollouts_with_contra[:args.max_heatmaps]:
        plot_heatmap(r, heatmap_dir)
    print(f"Generated {min(len(rollouts_with_contra), args.max_heatmaps)} heatmaps")

    # 2. Box plot
    plot_boxplot(results, out_dir)
    print("Generated box plot")

    # 3. Step position bar chart
    plot_step_position_bar(details, out_dir)
    print("Generated step position bar chart")

    # 4. Distance histogram
    plot_distance_histogram(details, out_dir)
    print("Generated distance histogram")

    # 5. Per-question summary
    plot_per_question_summary(results, out_dir)
    print("Generated per-question summary")

    print(f"\nAll visualizations saved to {out_dir}")


if __name__ == "__main__":
    main()
