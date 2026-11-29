"""Figures for the Phase B live-inference evaluation (docs/MILESTONE3_PHASE_B_EVALUATION.md), styled like scripts/plot-phase-a-eval.py.

Reads docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.json (every raw record; the file is only read) and writes, to docs/benchmarks/figures/:
  phase-b-eval-latency.{png,svg}          median total time per search, CPU-selected vs GPU-selected ParticleMcts
  phase-b-eval-gpu-overhead.{png,svg}     median of the 15 paired GPU/CPU - 1 ratios, total and search loop, per configuration
  phase-b-eval-unique-leaves.{png,svg}    unique nonterminal leaves evaluated per search vs N, against the nominal trajectory budget
  phase-b-eval-selector-latency.{png,svg} cumulative selector latency per search (GPU: host-observed select(), not kernel time)
  phase-b-eval-plotted-values.json        every plotted number with min-max, plus the derived statistics quoted in the report
Every timing value is a median of 15 measurements (3 independent processes x 5 repetitions), computed here from the raw records.
Paired values are medians of per-pair ratios, never ratios of medians.

Usage: python scripts/plot-phase-b-eval.py [report.json]   (requirements: scripts/requirements-plots.txt)
Palette: the Phase A slots, CPU = orange (Phase A's CPU BatchedMcts), GPU = aqua (Phase A's GPU descent), workload = blue; orange
and aqua are below 3:1 contrast on white, so every mark carries a direct value label.
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/benchmarks/MILESTONE3_PHASE_B_EVAL_2026-11-29.json"
OUT = ROOT / "docs/benchmarks/figures"

SERIES = {"cpu": "#f47230", "gpu": "#00b894"}
WORKLOAD = "#257de0"
LABEL = {"cpu": "ParticleMcts, CPU particle selection", "gpu": "ParticleMcts, GPU particle selection"}
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ROOTS = [("start", "Start position"), ("seeded-midgame", "Seeded midgame")]
NS = [16, 64, 256]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.titlecolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "svg.fonttype": "none",
})

report = json.loads(SRC.read_text(encoding="utf8"))
records = report["records"]
workload = report["provenance"]["workload"]
BUDGET = workload["trajectories"]
ITER = dict(zip(workload["particles"], workload["iterations"]))
CONDITIONS = (f"Nominal budget {BUDGET:,} particle trajectories per search (N × iterations); live Lc0 T1-256x10 (sha256 6b01974d…), DirectML on RTX 5060 Laptop GPU;\n"
              "WebGPU selection via Dawn D3D12 on the same GPU; Intel Core Ultra 9 275HX. Median of 15 measurements (3 processes × 5 repetitions).")


def pick(root, sel, n):
    rs = [r for r in records if r["root"] == root and r["selector"] == sel and r["particles"] == n]
    assert len(rs) == 15, (root, sel, n, len(rs))
    return rs


def pairs(root, n):
    out = []
    for g in pick(root, "gpu", n):
        (c,) = [r for r in pick(root, "cpu", n) if r["run"] == g["run"] and r["rep"] == g["rep"]]
        out.append((g, c))
    return out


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


def nticks(ax):
    ax.set_xticks(range(len(NS)), [f"N = {n}\n({ITER[n]} iterations)" for n in NS])


def legend(fig, keys=("cpu", "gpu"), labels=None):
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[k]) for k in keys]
    fig.legend(handles, labels or [LABEL[k] for k in keys], loc="upper center", ncol=len(keys), frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=12)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"phase-b-eval-{name}.{ext}", dpi=200)
    plt.close(fig)


def paired_bars(name, key, fmt, ylabel, caption, labels=None):
    """Two position panels on one y scale; CPU and GPU bars per N; medians labelled"""
    ymax = max(plotted[name][f"{root}|N{n}|{s}"]["median"] for root, _ in ROOTS for n in NS for s in SERIES) * 1.14
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, (root, title) in zip(axes, ROOTS):
        for i, n in enumerate(NS):
            for dx, s in ((-0.2, "cpu"), (0.2, "gpu")):
                v = plotted[name][f"{root}|N{n}|{s}"]["median"]
                ax.bar(i + dx, v, width=0.38, color=SERIES[s], edgecolor=SURFACE, linewidth=1.5)
                ax.text(i + dx, v + ymax * 0.01, fmt(v), ha="center", va="bottom", fontsize=11.5, color=TEXT)
        style(ax, ylabel if root == "start" else "")
        ax.set_title(title, loc="left", fontsize=15)
        nticks(ax)
        ax.set_ylim(0, ymax)
    legend(fig, labels=labels)
    fig.text(0.5, 0.012, caption + "\n" + CONDITIONS, ha="center", fontsize=9.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.13, 1, 0.92))
    save(fig, key)


plotted = {
    "source": str(SRC.relative_to(ROOT)).replace("\\", "/") if SRC.is_relative_to(ROOT) else SRC.name,
    "stamp": report["stamp"], "trajectories": BUDGET, "samplesPerValue": 15,
    "latency": {}, "gpuOverhead": {}, "uniqueLeaves": {}, "selectorLatency": {}, "derived": {},
}

for root, _ in ROOTS:
    for n in NS:
        for s in SERIES:
            rs = pick(root, s, n)
            k = f"{root}|N{n}|{s}"
            plotted["latency"][k] = stats([r["totalMs"] / 1000 for r in rs])
            plotted["selectorLatency"][k] = stats([r["selectorMs"] for r in rs])
            plotted["derived"][k] = {
                "totalMs": stats([r["totalMs"] for r in rs]),
                "setupMs": stats([r["setupMs"] for r in rs]),
                "selectorSetupMs": stats([r["selectorSetupMs"] for r in rs]),
                "searchCreateMs": stats([r["searchCreateMs"] for r in rs]),
                "loopMs": stats([r["loopMs"] for r in rs]),
                "selectorMs": stats([r["selectorMs"] for r in rs]),
                "selectorMsPerIteration": stats([r["selectorMs"] / r["iterations"] for r in rs]),
                "evaluatorMs": stats([r["evaluatorMs"] for r in rs]),
                "networkMs": stats([r["networkMs"] for r in rs]),
                # Per record, then aggregated: evaluator time outside the ORT run (encoding, history replay, priors, padding copy, awaits)
                "evaluatorOutsideOrtMs": stats([r["evaluatorMs"] - r["networkMs"] for r in rs]),
                "evaluatorOutsideOrtShare": stats([(r["evaluatorMs"] - r["networkMs"]) / r["evaluatorMs"] for r in rs]),
                # Loop time outside select() and outside the loop's evaluator calls (the root call is in setup)
                "otherLoopMs": stats([r["loopMs"] - r["selectorMs"] - (r["evaluatorMs"] - r["evaluatorPerCallMs"][0]) for r in rs]),
                "trajectoriesPerSecond": stats([1000 * r["trajectories"] / r["totalMs"] for r in rs]),
                "uniqueEvaluatedPerSecond": stats([1000 * r["uniqueEvaluated"] / r["totalMs"] for r in rs]),
                "loopUniqueEvaluatedPerSecond": stats([1000 * r["uniqueEvaluated"] / r["loopMs"] for r in rs]),
            }
        rs = pick(root, "cpu", n) + pick(root, "gpu", n)
        first = rs[0]
        counters = ["uniqueEvaluated", "duplicateTrajectories", "survivingTrajectories", "terminalTrajectories", "createdNodes", "createdTerminalNodes", "nodeCount", "evaluatorCalls", "iterationsWithoutCall", "networkSlots"]
        identical = all(all(r[c] == first[c] for c in counters) and r["evaluatorBatchSizes"] == first["evaluatorBatchSizes"] for r in rs)
        loop_batches = first["evaluatorBatchSizes"][1:]
        plotted["uniqueLeaves"][f"{root}|N{n}"] = {
            "identicalAcross30Searches": identical,
            **{c: first[c] for c in counters},
            "terminalSurvivors": first["survivingTrajectories"] - first["createdNodes"],
            "meanLoopBatch": sum(loop_batches) / len(loop_batches),
            "minLoopBatch": min(loop_batches),
            "maxLoopBatch": max(loop_batches),
            "paddedSlotUtilization": (first["uniqueEvaluated"] + 1) / first["networkSlots"],
            "accountingShortfall": BUDGET - (first["uniqueEvaluated"] + first["duplicateTrajectories"] + first["terminalTrajectories"]),
        }
        ps = pairs(root, n)
        pct = lambda f: stats([100 * (f(g) / f(c) - 1) for g, c in ps])  # noqa: E731
        plotted["gpuOverhead"][f"{root}|N{n}"] = {
            "totalPercent": pct(lambda r: r["totalMs"]),
            "loopPercent": pct(lambda r: r["loopMs"]),
            "gpuSlowerTotal": sum(g["totalMs"] > c["totalMs"] for g, c in ps),
            "gpuSlowerLoop": sum(g["loopMs"] > c["loopMs"] for g, c in ps),
            "selectorDeltaMs": stats([g["selectorMs"] - c["selectorMs"] for g, c in ps]),
            "setupDeltaMs": stats([g["setupMs"] - c["setupMs"] for g, c in ps]),
            "evaluatorDeltaMs": stats([g["evaluatorMs"] - c["evaluatorMs"] for g, c in ps]),
            "networkDeltaMs": stats([g["networkMs"] - c["networkMs"] for g, c in ps]),
            "otherLoopDeltaMs": stats([(g["loopMs"] - g["selectorMs"] - g["evaluatorMs"] + g["evaluatorPerCallMs"][0]) - (c["loopMs"] - c["selectorMs"] - c["evaluatorMs"] + c["evaluatorPerCallMs"][0]) for g, c in ps]),
            # For contrast only: the ratio of the two aggregate medians, which is not a paired statistic
            "ratioOfMediansTotalPercent": 100 * (statistics.median(g["totalMs"] for g, _ in ps) / statistics.median(c["totalMs"] for _, c in ps) - 1),
            "pairs": len(ps),
            "sameMove": sum(g["move"] == c["move"] for g, c in ps),
            "sameRootValue": sum(g["rootValue"] == c["rootValue"] for g, c in ps),
            "sameTop5": sum(g["rootTop5"] == c["rootTop5"] for g, c in ps),
        }

# ---- 1. End-to-end latency ----
paired_bars("latency", "latency", lambda v: f"{v:.2f} s", "Seconds per search (total)",
            "Total time per search: setup (GPU: selector creation; both: root evaluation) + search loop. Same N, seed and inference session for CPU and GPU.")

# ---- 2. Paired GPU overhead ----
configs = [(root, n) for root, _ in ROOTS for n in NS]
fig, ax = plt.subplots(figsize=(11, 6.4))
h = 0.36
ys = list(range(len(configs)))[::-1]
TOTAL_STYLE = {"facecolor": SERIES["gpu"], "edgecolor": SURFACE, "linewidth": 1.5}
LOOP_STYLE = {"facecolor": SERIES["gpu"], "alpha": 0.45, "edgecolor": SERIES["gpu"], "linewidth": 1.5}
vals = [plotted["gpuOverhead"][f"{r}|N{n}"][k]["median"] for r, n in configs for k in ("totalPercent", "loopPercent")]
xmax, xmin = max(vals), min(0, min(vals))
for y, (root, n) in zip(ys, configs):
    v = plotted["gpuOverhead"][f"{root}|N{n}"]
    for dy, key, kw in ((h / 2, "totalPercent", TOTAL_STYLE), (-h / 2, "loopPercent", LOOP_STYLE)):
        val = v[key]["median"]
        ax.barh(y + dy, val, height=h - 0.04, **kw)
        ax.text(val + xmax * 0.015, y + dy, f"{val:+.1f}%", va="center", fontsize=13, color=TEXT)
ax.axvline(0, color=TEXT2, linewidth=1.2)
ax.set_yticks(ys, [f"{dict(ROOTS)[r]}, N = {n}" for r, n in configs], fontsize=13)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.xaxis.grid(True, color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.set_xlim(xmin * 1.18, xmax * 1.22)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:+.1f}%" if x else "0%"))
ax.set_xlabel("GPU-selected time relative to CPU-selected ParticleMcts  (positive = GPU slower)")
handles = [plt.Rectangle((0, 0), 1, 1, **TOTAL_STYLE), plt.Rectangle((0, 0), 1, 1, **LOOP_STYLE)]
ax.legend(handles, ["Total latency (setup + search loop)", "Search loop only"], loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=2, frameon=False, fontsize=12)
fig.text(0.5, 0.012, "Median of 15 paired ratios (same process, repetition and DirectML session; order alternated). Not a ratio of medians; ranges in the report.\n" + CONDITIONS, ha="center", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.12, 1, 1))
save(fig, "gpu-overhead")

# ---- 3. Unique nonterminal leaves evaluated vs N ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
ymax = BUDGET * 1.16
for ax, (root, title) in zip(axes, ROOTS):
    for i, n in enumerate(NS):
        v = plotted["uniqueLeaves"][f"{root}|N{n}"]["uniqueEvaluated"]
        ax.bar(i, v, width=0.55, color=WORKLOAD, edgecolor=SURFACE, linewidth=1.5)
        ax.text(i, v - ymax * 0.015, f"{v:,}", ha="center", va="top", fontsize=13, color=SURFACE, fontweight="bold")
    ax.axhline(BUDGET, color=TEXT, linewidth=1.4, linestyle=(0, (5, 3)))
    ax.text(len(NS) - 0.5, BUDGET + ymax * 0.012, f"nominal budget: {BUDGET:,} particle trajectories", ha="right", va="bottom", fontsize=11.5, color=TEXT)
    style(ax, "Unique leaves evaluated per search" if root == "start" else "")
    ax.set_title(title, loc="left", fontsize=15)
    nticks(ax)
    ax.set_ylim(0, ymax)
fig.text(0.5, 0.012, "Unique nonterminal leaf positions sent to the evaluator during the search loop (root evaluation excluded); identical in all 30 searches per bar (CPU and GPU, every run and repetition).\n"
         "The gap to the budget is duplicate trajectories (merged by deduplication) and terminal endings, which need no evaluation.\n" + CONDITIONS,
         ha="center", fontsize=9.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.16, 1, 0.97))
save(fig, "unique-leaves")

# ---- 4. Cumulative selector latency ----
paired_bars("selectorLatency", "selector-latency", lambda v: f"{v:.1f} ms" if v < 100 else f"{v:.0f} ms", "Selector time per search (ms, all iterations)",
            "Sum of select() latency over all iterations. GPU: host-observed (dirty-node upload, dispatch, readback, decode), not kernel-only time, which was not measured.",
            labels=["CPU particle selection (CPU traversal)", "GPU particle selection (host-observed)"])

(OUT / "phase-b-eval-plotted-values.json").write_text(json.dumps(plotted, indent=1), encoding="utf8")
print("wrote", ", ".join(f"phase-b-eval-{n}.{{png,svg}}" for n in ("latency", "gpu-overhead", "unique-leaves", "selector-latency")), "and phase-b-eval-plotted-values.json")
