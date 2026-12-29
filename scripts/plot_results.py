"""Render the release figures from the archived aggregate final evaluation."""

import argparse
import json
from pathlib import Path


def plot(project: Path) -> None:
    """Generate two publication figures without accessing data or model weights."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = project / "results/final/evaluation.json"
    models = json.loads(path.read_text())["models"]
    output = project / "docs/assets"
    output.mkdir(parents=True, exist_ok=True)
    names = ("baseline", "improve_01", "selected")
    labels = ("Recovered XLM-R", "XLM-R 10k control", "DeBERTa 10k")
    colors = ("#9CA3AF", "#517397", "#087F73")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#334155",
            "text.color": "#1E293B",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
        }
    )
    entities = ("ALL", "PER", "LOC", "ORG", "MISC")
    fig, ax = plt.subplots(figsize=(10.5, 5.4), layout="constrained")
    for i, (name, label, color) in enumerate(zip(names, labels, colors)):
        values = [100 * models[name]["test"]["metrics"][t]["f1"] for t in entities]
        positions = [j + (i - 1) * 0.25 for j in range(len(entities))]
        bars = ax.bar(positions, values, width=0.23, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8.5, color="#334155")
    ax.set_xticks(range(len(entities)), ("Micro F1", "PER", "LOC", "ORG", "MISC"))
    ax.set_ylim(0, 106)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Exact-span F1 (%)")
    ax.set_title(
        "Frozen English test evaluation", loc="left", weight="bold", fontsize=16
    )
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    fig.savefig(output / "final_quality.png", dpi=160, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 4.8), layout="constrained")
    for i, precision in enumerate(("fp32", "fp16")):
        values = [
            next(
                run["sentences_per_second"]
                for run in models[name]["benchmark"]["runs"]
                if run["precision"] == precision
            )
            for name in names
        ]
        positions = [j + (i - 0.5) * 0.32 for j in range(len(names))]
        bars = ax.barh(
            positions,
            values,
            height=0.3,
            label=precision.upper(),
            color=("#517397", "#087F73")[i],
        )
        ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=10)
    ax.set_yticks(range(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 900)
    ax.set_xlabel("Sentences per second (higher is better)")
    ax.set_title(
        "Inference throughput on Tesla T4", loc="left", weight="bold", fontsize=16
    )
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.savefig(output / "final_throughput.png", dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Regenerate release figures from a chosen project directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[1]
    )
    plot(parser.parse_args().project)


if __name__ == "__main__":
    main()
