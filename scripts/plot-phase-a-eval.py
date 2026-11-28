"""Figures for the Phase A live-inference evaluation (docs/MILESTONE3_PHASE_A_EVALUATION.md), styled for presentation slides.

Reads docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.json (every raw record) and writes, to docs/benchmarks/figures/:
  phase-a-eval-latency.{png,svg}      median total time per search, as setup + search loop (stack sums exactly to the median total)
  phase-a-eval-throughput.{png,svg}   median search-loop simulations per second
  phase-a-eval-gpu-overhead.{png,svg} median paired GpuBatchedMcts / BatchedMcts - 1, total and search loop, per configuration
  phase-a-eval-plotted-values.json    every plotted number, with the min-max of each statistic (variability stays in the data)
Every plotted value is a median of 15 measurements (3 independent processes x 5 repetitions), computed here from the raw records.

Usage: python scripts/plot-phase-a-eval.py [report.json]   (requirements: scripts/requirements-plots.txt)
Palette: categorical slots 1-3 of the dataviz reference palette, validated on the light surface; orange and aqua are below 3:1
contrast there, so every mark carries a direct value label.
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/benchmarks/MILESTONE3_PHASE_A_EVAL_2026-11-28.json"
OUT = ROOT / "docs/benchmarks/figures"

SERIES = {"serial": "#257de0", "batched": "#f47230", "gpu": "#00b894"}
LABEL = {"serial": "SerialMcts (B = 1)", "batched": "BatchedMcts (CPU)", "gpu": "GpuBatchedMcts (GPU descent)"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ROOTS = [("start", "Start position"), ("seeded-midgame", "Seeded midgame")]
GROUPS = [("serial", 1), ("batched", 16), ("gpu", 16), ("batched", 64), ("gpu", 64)]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "svg.fonttype": "none", "hatch.color": SURFACE, "hatch.linewidth": 1.5,
})

report = json.loads(SRC.read_text(encoding="utf8"))
records = report["records"]
nodes = report["provenance"]["workload"]["nodes"]
CONDITIONS = f"{nodes} simulations, live Lc0 inference (DirectML, RTX 5060), PMCTS v4. Median of 15 measurements (3 processes × 5 repetitions)."


def pick(root, method, b):
    return [r for r in records if r["root"] == root and r["method"] == method and r["batchSize"] == b]


def stats(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def style(ax, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


POSITIONS = [0, 1.4, 2.25, 3.65, 4.5]


def xticks(ax):
    ax.set_xticks([0, 1.825, 4.075], ["B = 1", "B = 16", "B = 64"])


def legend(fig, extra=()):
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[m]) for m in SERIES] + [h for h, _ in extra]
    labels = [LABEL[m] for m in SERIES] + [l for _, l in extra]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=12)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"phase-a-eval-{name}.{ext}", dpi=200)
    plt.close(fig)


plotted = {"source": str(SRC.relative_to(ROOT)).replace("\\", "/"), "stamp": report["stamp"], "nodes": nodes, "samplesPerValue": 15, "latency": {}, "throughput": {}, "gpuOverhead": {}}

# ---- 1. Total search latency: median total, split as median setup + (median total - median setup) ----
for root, _ in ROOTS:
    for m, b in GROUPS:
        rs = pick(root, m, b)
        total = stats([r["totalMs"] / 1000 for r in rs])
        setup = stats([r["createMs"] / 1000 for r in rs])
        plotted["latency"][f"{root}|{m}|B{b}"] = {
            "totalSeconds": total,
            "setupSeconds": setup,
            # The loop segment is defined so that the stack equals the median total exactly; medians are not additive
            "loopSegmentSeconds": total["median"] - setup["median"],
            "loopSecondsMedianForReference": stats([r["loopMs"] / 1000 for r in rs]),
        }
ymax = max(v["totalSeconds"]["median"] for v in plotted["latency"].values()) * 1.12
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
for ax, (root, title) in zip(axes, ROOTS):
    for x, (m, b) in zip(POSITIONS, GROUPS):
        v = plotted["latency"][f"{root}|{m}|B{b}"]
        ax.bar(x, v["loopSegmentSeconds"], width=0.8, color=SERIES[m], edgecolor=SURFACE, linewidth=1.5)
        ax.bar(x, v["setupSeconds"]["median"], bottom=v["loopSegmentSeconds"], width=0.8, color=SERIES[m], edgecolor=SURFACE, linewidth=1.5, hatch="///", alpha=0.55)
        ax.text(x, v["totalSeconds"]["median"] + ymax * 0.01, f"{v['totalSeconds']['median']:.2f} s", ha="center", va="bottom", fontsize=13, color=TEXT)
    style(ax, "Seconds per search" if root == "start" else "")
    ax.set_title(title, loc="left", fontsize=15)
    xticks(ax)
    ax.set_ylim(0, ymax)
setup_handle = plt.Rectangle((0, 0), 1, 1, facecolor="#999999", alpha=0.55, hatch="///", edgecolor=SURFACE)
legend(fig, extra=[(setup_handle, "Setup (hatched)")])
fig.text(0.5, 0.012, "Total time per search. Hatched: median setup (root evaluation; GPU: also pipeline compilation and arena upload); solid: remainder of the median total.\n" + CONDITIONS,
         ha="center", fontsize=10.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.08, 1, 0.92))
save(fig, "latency")

# ---- 2. Search throughput: median search-loop simulations per second ----
for root, _ in ROOTS:
    for m, b in GROUPS:
        plotted["throughput"][f"{root}|{m}|B{b}"] = stats([1000 * r["simulations"] / r["loopMs"] for r in pick(root, m, b)])
ymax = max(v["median"] for v in plotted["throughput"].values()) * 1.12
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
for ax, (root, title) in zip(axes, ROOTS):
    for x, (m, b) in zip(POSITIONS, GROUPS):
        s = plotted["throughput"][f"{root}|{m}|B{b}"]
        ax.bar(x, s["median"], width=0.8, color=SERIES[m], edgecolor=SURFACE, linewidth=1.5)
        ax.text(x, s["median"] + ymax * 0.01, f"{s['median']:.0f}", ha="center", va="bottom", fontsize=13, color=TEXT)
    style(ax, "Simulations per second (search loop)" if root == "start" else "")
    ax.set_title(title, loc="left", fontsize=15)
    xticks(ax)
    ax.set_ylim(0, ymax)
legend(fig)
fig.text(0.5, 0.012, "Search-loop throughput (setup excluded).\n" + CONDITIONS, ha="center", fontsize=10.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.08, 1, 0.92))
save(fig, "throughput")

# ---- 3. GPU-descent overhead: grouped horizontal bars, median of 15 paired ratios ----
configs = [(root, b) for root, _ in ROOTS for b in (16, 64)]
for root, b in configs:
    pairs = []
    for g in pick(root, "gpu", b):
        c = next(r for r in pick(root, "batched", b) if r["run"] == g["run"] and r["rep"] == g["rep"])
        pairs.append((100 * (g["totalMs"] / c["totalMs"] - 1), 100 * (g["loopMs"] / c["loopMs"] - 1), g["createMs"] - c["createMs"]))
    plotted["gpuOverhead"][f"{root}|B{b}"] = {"totalPercent": stats([p[0] for p in pairs]), "loopPercent": stats([p[1] for p in pairs]), "extraSetupMs": stats([p[2] for p in pairs])}

fig, ax = plt.subplots(figsize=(11, 5.6))
h = 0.36
ys = list(range(len(configs)))[::-1]
TOTAL_STYLE = {"facecolor": SERIES["gpu"], "edgecolor": SURFACE, "linewidth": 1.5}
LOOP_STYLE = {"facecolor": SERIES["gpu"], "alpha": 0.45, "edgecolor": SERIES["gpu"], "linewidth": 1.5}
xmax = max(v[k]["median"] for v in plotted["gpuOverhead"].values() for k in ("totalPercent", "loopPercent"))
for y, (root, b) in zip(ys, configs):
    v = plotted["gpuOverhead"][f"{root}|B{b}"]
    for dy, key, kw in ((h / 2, "totalPercent", TOTAL_STYLE), (-h / 2, "loopPercent", LOOP_STYLE)):
        val = v[key]["median"]
        ax.barh(y + dy, val, height=h - 0.04, **kw)
        ax.text(val + xmax * 0.015, y + dy, f"{val:+.1f}%", va="center", fontsize=13, color=TEXT)
ax.axvline(0, color=TEXT2, linewidth=1.2)
ax.set_yticks(ys, [f"{dict(ROOTS)[r]}, B = {b}" for r, b in configs], fontsize=13)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_xlim(0, xmax * 1.18)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:+.0f}%" if x else "0%"))
ax.set_xlabel("Time relative to BatchedMcts at the same B  (positive = GPU descent slower)")
handles = [plt.Rectangle((0, 0), 1, 1, **TOTAL_STYLE), plt.Rectangle((0, 0), 1, 1, **LOOP_STYLE)]
ax.legend(handles, ["Total latency (setup + search loop)", "Search loop only"], loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=12)
fig.text(0.5, 0.012, "Paired per repetition: same process, same DirectML session, interleaved order.\n" + CONDITIONS, ha="center", fontsize=10.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "gpu-overhead")

(OUT / "phase-a-eval-plotted-values.json").write_text(json.dumps(plotted, indent=1), encoding="utf8")
print("wrote", ", ".join(f"phase-a-eval-{n}.{{png,svg}}" for n in ("latency", "throughput", "gpu-overhead")), "and phase-a-eval-plotted-values.json")
