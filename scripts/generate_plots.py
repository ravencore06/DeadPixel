import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_transformations import analyze_transformations

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "results" / "cifar10_benchmark"
EXPERIMENT_DIR = PROJECT_ROOT / "results" / "cifar10_experiment_001"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

METHOD_COLORS = {
    "sha256": "#2b5c8f",
    "phash": "#2e8b57",
    "resnet18": "#d95f02",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_method_comparison(benchmark_rows: list[dict], output_path: Path) -> None:
    labels = ["SHA-256\n(exact)", "pHash\n(threshold=8)", "ResNet-18\n(threshold=0.95)"]
    precision = [row["precision"] for row in benchmark_rows]
    recall = [row["recall"] for row in benchmark_rows]
    f1 = [row["f1_score"] for row in benchmark_rows]
    runtimes = [row["runtime_seconds"] for row in benchmark_rows]

    x = np.arange(len(labels))
    width = 0.24

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]}
    )

    bars_p = ax1.bar(x - width, precision, width, label="Precision", color="#2b5c8f")
    bars_r = ax1.bar(x, recall, width, label="Recall", color="#2e8b57")
    bars_f = ax1.bar(x + width, f1, width, label="F1-Score", color="#d95f02")

    for bars in (bars_p, bars_r, bars_f):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score")
    ax1.set_title("Detection Performance (CIFAR-10, 240k Pairs)")
    ax1.legend(loc="upper right", frameon=True)

    runtime_colors = [
        METHOD_COLORS["sha256"],
        METHOD_COLORS["phash"],
        METHOD_COLORS["resnet18"],
    ]
    bars_t = ax2.bar(x, runtimes, width=0.5, color=runtime_colors)
    for bar in bars_t:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(runtimes) * 1.18)
    ax2.set_ylabel("Runtime (seconds, CPU)")
    ax2.set_title("Execution Runtime on Windows CPU")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_transformation_breakdown(
    transformation_summary: dict[str, dict[str, tuple[int, int]]],
    output_path: Path,
) -> None:
    transformations = ["exact", "resize", "jpeg_compression", "crop"]
    display_names = ["Exact", "Resize (75%)", "JPEG (Q=70)", "Crop (80% center)"]
    methods = [
        ("sha256", "SHA-256"),
        ("phash", "pHash (t=8)"),
        ("resnet18", "ResNet-18 (t=0.95)"),
    ]

    x = np.arange(len(transformations))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.8))

    for idx, (method_key, method_label) in enumerate(methods):
        rates = [
            100.0
            * transformation_summary[method_key][t][0]
            / transformation_summary[method_key][t][1]
            for t in transformations
        ]
        counts = [transformation_summary[method_key][t] for t in transformations]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            rates,
            width,
            label=method_label,
            color=METHOD_COLORS[method_key],
        )
        for bar, (tp, total) in zip(bars, counts):
            h = bar.get_height()
            ax.annotate(
                f"{tp}/{total}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(display_names)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title("Leakage Detection Rate by Image Transformation")
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_sensitivity(sensitivity_data: dict, output_path: Path) -> None:
    phash_rows = sensitivity_data["phash"]
    resnet_rows = sensitivity_data["resnet18"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)

    p_thresh = [row["threshold"] for row in phash_rows]
    ax1.plot(
        p_thresh,
        [row["precision"] for row in phash_rows],
        marker="o",
        linewidth=2,
        label="Precision",
        color="#2b5c8f",
    )
    ax1.plot(
        p_thresh,
        [row["recall"] for row in phash_rows],
        marker="s",
        linewidth=2,
        label="Recall",
        color="#2e8b57",
    )
    ax1.plot(
        p_thresh,
        [row["f1_score"] for row in phash_rows],
        marker="^",
        linewidth=2.2,
        label="F1-Score",
        color="#d95f02",
    )
    ax1.axvline(8, color="#444444", linestyle="--", linewidth=1.3, label="Default (t=8)")
    ax1.set_title("pHash Threshold Sensitivity")
    ax1.set_xlabel("Hamming Distance Threshold (Strict -> Loose)")
    ax1.set_ylabel("Score")
    ax1.set_xticks(p_thresh)
    ax1.set_ylim(-0.03, 1.08)
    ax1.legend(loc="center right", frameon=True)

    r_thresh = [row["threshold"] for row in resnet_rows]
    ax2.plot(
        r_thresh,
        [row["precision"] for row in resnet_rows],
        marker="o",
        linewidth=2,
        label="Precision",
        color="#2b5c8f",
    )
    ax2.plot(
        r_thresh,
        [row["recall"] for row in resnet_rows],
        marker="s",
        linewidth=2,
        label="Recall",
        color="#2e8b57",
    )
    ax2.plot(
        r_thresh,
        [row["f1_score"] for row in resnet_rows],
        marker="^",
        linewidth=2.2,
        label="F1-Score",
        color="#d95f02",
    )
    ax2.axvline(0.95, color="#444444", linestyle="--", linewidth=1.3, label="Default (t=0.95)")
    ax2.axvline(0.92, color="#7b3294", linestyle=":", linewidth=1.6, label="Peak F1 (t=0.92)")
    ax2.invert_xaxis()
    ax2.set_title("ResNet-18 Threshold Sensitivity")
    ax2.set_xlabel("Cosine Similarity Threshold (Strict -> Loose)")
    ax2.set_xticks(r_thresh)
    ax2.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax2.legend(loc="center right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with (BENCHMARK_DIR / "benchmark_summary.json").open("r", encoding="utf-8") as f:
        benchmark_rows = json.load(f)

    with (BENCHMARK_DIR / "threshold_sensitivity.json").open("r", encoding="utf-8") as f:
        sensitivity_data = json.load(f)

    transformation_summary = analyze_transformations(EXPERIMENT_DIR, BENCHMARK_DIR)

    method_path = FIGURES_DIR / "method_comparison.png"
    transform_path = FIGURES_DIR / "transformation_breakdown.png"
    sensitivity_path = FIGURES_DIR / "threshold_sensitivity.png"

    plot_method_comparison(benchmark_rows, method_path)
    plot_transformation_breakdown(transformation_summary, transform_path)
    plot_threshold_sensitivity(sensitivity_data, sensitivity_path)

    print(f"Generated: {method_path}")
    print(f"Generated: {transform_path}")
    print(f"Generated: {sensitivity_path}")


if __name__ == "__main__":
    main()
