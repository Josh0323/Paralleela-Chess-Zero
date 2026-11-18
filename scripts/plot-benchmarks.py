#!/usr/bin/env python3
"""Milestone 2 benchmark figures, drawn only from committed JSON reports.

Charts (written to docs/benchmarks/figures/, PNG and SVG):
  inference-throughput   full-network lc0 inference, positions/s vs batch size (Node ONNX Runtime)
  inference-latency      the same runs, ms per batch vs batch size
  dml-session-reuse      DirectML NVIDIA session-reuse diagnostic (B = 1, 2, 4, 16)
  puct-selection         WebGPU PUCT tree selection (PR #5 report), selections/s vs batch size

Every plotted number is read from a report and also written to a values manifest beside the figures, so it can be
checked against the source. Nothing is interpolated, smoothed or extrapolated.

Usage (from the repository root):
  python -m pip install -r scripts/requirements-plots.txt
  python scripts/plot-benchmarks.py           # regenerate the figures
  python scripts/plot-benchmarks.py --check   # regenerate in a temporary folder and compare with the committed files

Output is deterministic for a given matplotlib version: no timestamps or tool versions are embedded, SVG ids are
salted with a fixed string, text is drawn as paths, and the bundled DejaVu Sans font is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = "docs/benchmarks"
FIGURES = f"{BENCH}/figures"

INFERENCE_REPORT = f"{BENCH}/MILESTONE2_INFERENCE_BENCH_REPEATED_2026-11-17.json"
DIAGNOSTIC_REPORT = f"{BENCH}/MILESTONE2_INFERENCE_DML_DIAGNOSTIC_2026-11-17.json"
MODEL_SHA256 = "6b01974db0bf4f7c77ef8e00cdbe211333cf02d59c2b0f33348519254f5c4aea"

# PR #5's primary (AC-verified) GPU selection report. Read from the working tree when present (after PR #5 merges),
# otherwise from PR #5's commit. Either way its LF-normalized bytes must hash to PUCT_SHA256.
PUCT_REPORT = f"{BENCH}/MILESTONE2_GPU_SELECT_BENCH_AC.json"
PUCT_COMMIT = "40ffeaf7ac508b909de1bf672c5124334661572a"
PUCT_SHA256 = "f25f4f8445bdc6abb1ae2e11ce1e930002ba664eaf3edffcf1dfc88047b05dad"

# ---------------------------------------------------------------- style (light chart surface, validated palette)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Categorical slots, validated all-pairs per chart with the dataviz palette validator (light surface)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED, YELLOW, VIOLET = "#e34948", "#eda100", "#6250d6"

BACKENDS = [  # (report id, legend name, colour); colour follows the backend in every inference chart
    ("node-dml-nvidia", "DirectML · NVIDIA RTX 5060 Laptop", BLUE),
    ("node-webgpu-nvidia", "WebGPU · NVIDIA RTX 5060 Laptop", ORANGE),
    ("node-cpu-t16", "CPU · 16 threads (Core Ultra 9 275HX)", AQUA),
]

FIG_SIZE = (12.0, 6.75)  # 16:9
DPI = 200

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.labelsize": 14,
        "axes.linewidth": 1.0,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.frameon": False,
        "legend.fontsize": 13,
        "svg.fonttype": "path",
        "svg.hashsalt": "paralleela-milestone2-figures",
        "path.simplify": False,
    }
)

# ---------------------------------------------------------------- sources


def normalized_sha256(data: bytes) -> str:
    """sha256 of the bytes with CRLF folded to LF, so a Windows checkout (core.autocrlf) hashes like the git blob"""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def load_committed(path: str) -> tuple[dict, str]:
    data = (ROOT / path).read_bytes()
    return json.loads(data), normalized_sha256(data)


def load_puct() -> tuple[dict, str, str] | None:
    """Returns (report, sha256, where) or None when the PR #5 report is not reachable"""
    disk = ROOT / PUCT_REPORT
    if disk.exists():
        data, where = disk.read_bytes(), PUCT_REPORT
    else:
        try:
            data = subprocess.run(
                ["git", "-C", str(ROOT), "show", f"{PUCT_COMMIT}:{PUCT_REPORT}"], check=True, capture_output=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
        where = f"{PUCT_COMMIT[:7]}:{PUCT_REPORT}"
    sha = normalized_sha256(data)
    if sha != PUCT_SHA256:
        raise SystemExit(f"{where}: sha256 {sha} is not the pinned PR #5 report {PUCT_SHA256}; refusing to plot it")
    return json.loads(data), sha, where


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Source check failed: {message}")


def close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def inference_series(report: dict) -> dict:
    check(report["model"]["sha256"] == MODEL_SHA256, "inference report model sha256")
    check(report["method"]["runs"] == 3, "inference report run count")
    rows = {row["id"]: row for row in report["rows"]}
    out = {}
    for rid, _, _ in BACKENDS:
        points = []
        for a in sorted(rows[rid]["aggregate"], key=lambda a: a["batch"]):
            check(a["valid"] and a["validRuns"] == a["expectedRuns"] == 3, f"{rid} B={a['batch']} is not valid in all 3 runs")
            b, med, lo, hi = a["batch"], a["medianOfRunMediansMs"], a["minRunMedianMs"], a["maxRunMedianMs"]
            check(close(a["positionsPerSecond"], 1000 * b / med), f"{rid} B={b} positions/s")
            points.append(
                {
                    "batch": b,
                    "medianOfRunMediansMs": med,
                    "minRunMedianMs": lo,
                    "maxRunMedianMs": hi,
                    "positionsPerSecond": a["positionsPerSecond"],
                    "positionsPerSecondSlowestRun": 1000 * b / hi,
                    "positionsPerSecondFastestRun": 1000 * b / lo,
                }
            )
        out[rid] = points
    return out


DIAG_VARIANTS = [  # (report id, legend name, colour)
    ("shared-ascending", "One session reused, smallest batch first (1 → 2 → 4 → 16)", RED),
    ("shared-descending", "One session reused, largest batch first (16 → 4 → 2 → 1)", YELLOW),
    ("fresh-per-batch", "Fresh process and session per batch size (method used for the headline)", BLUE),
]
DIAG_FIRST = {"shared-ascending": 1, "shared-descending": 16}  # the first batch size each reused session ran


def diagnostic_series(report: dict) -> dict:
    check(report["model"]["sha256"] == MODEL_SHA256, "diagnostic report model sha256")
    out = {}
    for vid, _, _ in DIAG_VARIANTS:
        variant = report["variants"][vid]
        check(len(variant["repeats"]) == 3, f"{vid} repeats")
        if vid in DIAG_FIRST:
            first = {c["batchSizes"][0] for rep in variant["repeats"] for c in rep["children"]}
            check(first == {DIAG_FIRST[vid]}, f"{vid} first batch size")
        points = []
        for a in sorted(variant["aggregate"], key=lambda a: a["batch"]):
            check(a["valid"] and a["validRuns"] == 3, f"{vid} B={a['batch']} validity")
            points.append(
                {
                    "batch": a["batch"],
                    "medianOfRepeatMediansMs": a["medianOfRunMediansMs"],
                    "minRepeatMedianMs": a["minRunMedianMs"],
                    "maxRepeatMedianMs": a["maxRunMedianMs"],
                }
            )
        out[vid] = points
    return out


PUCT_METHODS = [  # (report key, throughput key, legend name, colour)
    ("gpuEndToEndMs", "gpuEndToEnd", "WebGPU selection, end to end", ORANGE),
    ("cpuMs", "cpu", "CPU reference loop (Stage 1)", AQUA),
    ("cpuLeanMs", "cpuLean", "Lean CPU baseline", VIOLET),
]


def puct_series(report: dict) -> dict:
    check(report.get("power") == "AC-verified" and report.get("smoke") is False, "PUCT report is not the AC-verified full run")
    adapter = next(a for a in report["adapters"] if a["name"].startswith("NVIDIA"))
    check(adapter["status"] == "COMPLETED" and adapter["power"]["label"] == "AC-verified", "NVIDIA adapter status/power")
    out = []
    for w in adapter["data"]["workloads"]:
        points = []
        for b in w["batches"]:
            c = b["correctness"]
            check(c["counts"]["FAIL"] == 0 and c["counts"]["EXACT"] == c["total"] == b["size"], f"{w['name']} B={b['size']} correctness")
            point = {"batch": b["size"], "allSelectionsExact": True}
            for key, tkey, _, _ in PUCT_METHODS:
                med = b[key]["median"]
                check(close(b["throughputRequestsPerSec"][tkey], 1000 * b["size"] / med), f"{w['name']} B={b['size']} {tkey} throughput")
                point[f"{key}Median"] = med
                point[f"{tkey}SelectionsPerSecond"] = b["throughputRequestsPerSec"][tkey]
            points.append(point)
        out.append({"workload": w["name"], "nodes": w["nodes"], "edges": w["edges"], "points": points})
    return {"adapter": adapter["name"], "workloads": out}


# ---------------------------------------------------------------- drawing helpers


LEFT = 0.095


def new_figure(title: str, subtitle: str, footer: str, panels: int = 1, top: float = 0.80):
    fig, axes = plt.subplots(1, panels, figsize=FIG_SIZE, dpi=DPI, sharey=panels > 1)
    wrapped = "\n".join(textwrap.fill(par, width=138) for par in footer.split("\n"))
    lines = wrapped.count("\n") + 1  # the plot area starts above the footer and the x-axis label band
    fig.subplots_adjust(left=LEFT, right=0.82 if panels == 1 else 0.97, top=top, bottom=0.135 + 0.026 * lines, wspace=0.08)
    fig.text(LEFT, 0.935, title, fontsize=21, fontweight="bold", color=INK, ha="left", va="baseline")
    fig.text(LEFT, 0.885, subtitle, fontsize=13, color=INK_2, ha="left", va="baseline")
    fig.text(LEFT, 0.018, wrapped, fontsize=10.5, color=MUTED, ha="left", va="bottom", linespacing=1.45)
    for ax in axes if panels > 1 else [axes]:
        style_axes(ax)
    return fig, axes


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=1.0, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=8)


def batch_axis(ax, batches: list[int], label: str = "Batch size (positions per call)") -> None:
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(batches))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax.set_xlim(batches[0] / 1.35, batches[-1] * 1.35)
    ax.set_xlabel(label, labelpad=10)


def range_whiskers(ax, xs, centres, lows, highs, zorder: float) -> None:
    """Capped dark whiskers from min(lows, highs) to max(lows, highs), drawn above the marks so short ranges stay visible"""
    bottom = [c - min(lo, hi) for c, lo, hi in zip(centres, lows, highs)]
    top = [max(lo, hi) - c for c, lo, hi in zip(centres, lows, highs)]
    ax.errorbar(xs, centres, yerr=[bottom, top], fmt="none", ecolor=INK, elinewidth=1.4, capsize=5, capthick=1.4, zorder=zorder)


def line(ax, xs, ys, colour, label, lows=None, highs=None, z: float = 0) -> None:
    ax.plot(xs, ys, color=colour, linewidth=2.4, solid_joinstyle="round", solid_capstyle="round", zorder=3 + z, label=label)
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=8.5, markerfacecolor=colour, markeredgecolor=SURFACE, markeredgewidth=2, zorder=4 + z)
    if lows is not None:
        range_whiskers(ax, xs, ys, lows, highs, zorder=6 + z)


def end_label(ax, x, y, text) -> None:
    ax.annotate(text, (x, y), xytext=(14, 0), textcoords="offset points", va="center", ha="left", fontsize=13, color=INK, fontweight="bold")


def save(fig, out_dir: Path, name: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext, meta in (("png", {"Software": None}), ("svg", {"Date": None, "Creator": None})):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, format=ext, metadata=meta)
        if ext == "svg":  # matplotlib leaves trailing spaces in path data; strip them (newlines still separate commands)
            text = path.read_text(encoding="utf-8")
            path.write_text("\n".join(row.rstrip() for row in text.split("\n")), encoding="utf-8", newline="\n")
        written.append(path.name)
    plt.close(fig)
    return written


SOURCE_NOTE_INFERENCE = (
    "Points: median of 3 independent run medians. Black capped whiskers: fastest to slowest run median (often shorter than the marker). "
    "Positions/s = batch size ÷ median time per batch. Fresh process and session per batch size; "
    "2 shape ops stay on CPU for both GPU providers. Node only (onnxruntime-node): not the browser app, not custom WGSL layers. "
    "Balanced power plan, AC power, GPU clocks not pinned.\n"
    f"Source: {INFERENCE_REPORT}"
)
SUBTITLE_INFERENCE = "lc0 T1-256x10 ONNX model · ONNX Runtime 1.31.1 in Node · one laptop"


def fmt_rate(v: float) -> str:
    return f"{v:,.0f}/s"


def fmt_ms(v: float) -> str:
    return f"{v:,.1f} ms" if v < 100 else f"{v:,.0f} ms"


# ---------------------------------------------------------------- charts


def chart_throughput(series: dict, out_dir: Path) -> list[str]:
    fig, ax = new_figure("Full-network lc0 inference throughput", SUBTITLE_INFERENCE, SOURCE_NOTE_INFERENCE)
    batches = [p["batch"] for p in series[BACKENDS[0][0]]]
    for rid, name, colour in BACKENDS:
        pts = series[rid]
        xs = [p["batch"] for p in pts]
        line(ax, xs, [p["positionsPerSecond"] for p in pts], colour, name,
             [p["positionsPerSecondSlowestRun"] for p in pts], [p["positionsPerSecondFastestRun"] for p in pts])
        end_label(ax, xs[-1], pts[-1]["positionsPerSecond"], fmt_rate(pts[-1]["positionsPerSecond"]))
    batch_axis(ax, batches)
    top = max(p["positionsPerSecondFastestRun"] for pts in series.values() for p in pts)
    step = 500
    ax.set_ylim(0, (int(top // step) + 1) * step)
    ax.yaxis.set_major_locator(FixedLocator(list(range(0, int(ax.get_ylim()[1]) + 1, step))))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("Positions per second (higher is better)", labelpad=10)
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    return save(fig, out_dir, "inference-throughput")


def chart_latency(series: dict, out_dir: Path) -> list[str]:
    fig, ax = new_figure("Full-network lc0 inference latency per batch", SUBTITLE_INFERENCE, SOURCE_NOTE_INFERENCE)
    batches = [p["batch"] for p in series[BACKENDS[0][0]]]
    for rid, name, colour in BACKENDS:
        pts = series[rid]
        xs = [p["batch"] for p in pts]
        line(ax, xs, [p["medianOfRunMediansMs"] for p in pts], colour, name,
             [p["minRunMedianMs"] for p in pts], [p["maxRunMedianMs"] for p in pts])
        end_label(ax, xs[-1], pts[-1]["medianOfRunMediansMs"], fmt_ms(pts[-1]["medianOfRunMediansMs"]))
    batch_axis(ax, batches)
    ax.set_yscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    lo = min(p["minRunMedianMs"] for pts in series.values() for p in pts)
    hi = max(p["maxRunMedianMs"] for pts in series.values() for p in pts)
    ax.set_ylim(lo / 1.4, hi * 1.4)
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo / 1.4 <= t <= hi * 1.4]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f} ms"))
    ax.set_ylabel("Time per batch, log scale (lower is better)", labelpad=10)
    ax.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    return save(fig, out_dir, "inference-latency")


def chart_dml(series: dict, out_dir: Path) -> list[str]:
    reused = [p for vid in DIAG_FIRST for p in series[vid] if p["batch"] != DIAG_FIRST[vid]]
    fresh = series["fresh-per-batch"]
    subtitle = (
        f"NVIDIA RTX 5060 Laptop · reused session after its first batch size: {min(p['medianOfRepeatMediansMs'] for p in reused):.1f}–"
        f"{max(p['medianOfRepeatMediansMs'] for p in reused):.1f} ms · fresh session: "
        f"{min(p['medianOfRepeatMediansMs'] for p in fresh):.1f}–{max(p['medianOfRepeatMediansMs'] for p in fresh):.1f} ms"
    )
    footer = (
        "Bars: median of 3 repeats per variant. Black capped whiskers: fastest to slowest repeat median. A reused DirectML session is fast only for the "
        "first batch size it runs. freeDimensionOverrides (not shown) had no observable effect. Node onnxruntime-node 1.31.1.\n"
        f"Source: {DIAGNOSTIC_REPORT}"
    )
    fig, ax = new_figure("DirectML session reuse distorts batch timings", subtitle, footer)
    fig.subplots_adjust(right=0.97)
    batches = [p["batch"] for p in fresh]
    width, gap = 0.22, 0.03
    offsets = [(i - 1) * (width + gap) for i in range(len(DIAG_VARIANTS))]
    for (vid, name, colour), off in zip(DIAG_VARIANTS, offsets):
        pts = series[vid]
        xs = [i + off for i in range(len(pts))]
        meds = [p["medianOfRepeatMediansMs"] for p in pts]
        ax.bar(xs, meds, width=width, color=colour, label=name, zorder=3, linewidth=0)
        range_whiskers(ax, xs, meds, [p["minRepeatMedianMs"] for p in pts], [p["maxRepeatMedianMs"] for p in pts], zorder=4)
        if vid in DIAG_FIRST:
            i = batches.index(DIAG_FIRST[vid])
            top = max(meds[i], pts[i]["maxRepeatMedianMs"])
            ax.annotate(f"first in\nsession\n{meds[i]:.1f} ms", (xs[i], top), xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11.5, color=INK, linespacing=1.15)
    ax.set_xticks(range(len(batches)))
    ax.set_xticklabels([f"B = {b}" for b in batches])
    ax.set_xlim(-0.6, len(batches) - 0.4)
    ax.set_xlabel("Batch size measured", labelpad=10)
    hi = max(p["maxRepeatMedianMs"] for pts in series.values() for p in pts)
    ax.set_ylim(0, (int(hi // 10) + 3) * 10)  # headroom so the legend clears the tallest whisker
    ax.yaxis.set_major_locator(FixedLocator(list(range(0, int(ax.get_ylim()[1]) + 1, 10))))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} ms"))
    ax.set_ylabel("Median time per batch (lower is better)", labelpad=10)
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.2)
    return save(fig, out_dir, "dml-session-reuse")


def chart_puct(puct: dict, where: str, out_dir: Path) -> list[str]:
    footer = (
        "One PUCT selection step on immutable tree snapshots (selection only: not MCTS, not neural-network inference). Selections/s = batch "
        "size ÷ median time per call. WebGPU end to end: production GpuSelector.select on a GPU-resident snapshot, excluding snapshot "
        "serialization and upload. CPU reference: Stage 1 selectPuctAction with per-call validation. Lean CPU: validation-free loop with "
        "precomputed tables. Single AC-verified run (the report stores medians only, so no whiskers): median of 50 (B ≤ 256), 30 (B = 4,096) "
        "or 15 (B = 65,536) repetitions; every GPU selection matched the CPU reference exactly. dawn.node WebGPU in Node.\n"
        f"Source: PR #5 report {where}"
    )
    fig, axes = new_figure("WebGPU PUCT tree selection throughput", "One selection step on the NVIDIA RTX 5060 Laptop GPU vs two CPU baselines · two workloads",
                           footer, panels=2, top=0.72)
    all_rates = []
    for ax, w in zip(axes, puct["workloads"]):
        pts = w["points"]
        xs = [p["batch"] for p in pts]
        for key, tkey, name, colour in PUCT_METHODS:
            ys = [p[f"{tkey}SelectionsPerSecond"] for p in pts]
            all_rates += ys
            line(ax, xs, ys, colour, name, z=2 if key == "gpuEndToEndMs" else 0)  # GPU series drawn on top where it meets lean CPU
        batch_axis(ax, xs, "Batch size (selection requests per call)")
        ax.set_xlim(xs[0] / 2.2, xs[-1] * 2.2)
        title = w["workload"].split("(")[0].split(",")[0].strip()  # e.g. "W2 seeded midgame"
        ax.set_title(f"{title} · {w['nodes']:,} nodes, {w['edges']:,} edges", fontsize=14, color=INK, loc="left", pad=10)
        ax.set_yscale("log")
    lo, hi = min(all_rates), max(all_rates)
    bottom, top = 10 ** math.floor(math.log10(lo)), hi * 1.8
    names = {10 ** k: label for k, label in [(2, "100"), (3, "1K"), (4, "10K"), (5, "100K"), (6, "1M"), (7, "10M"), (8, "100M")]}
    for ax in axes:
        ax.set_ylim(bottom, top)
        ax.yaxis.set_major_locator(FixedLocator([t for t in names if bottom <= t <= top]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: names.get(int(round(v)), f"{v:g}")))
    axes[0].set_ylabel("Selections per second, log scale (higher is better)", labelpad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(LEFT - 0.008, 0.865), ncol=3, handlelength=1.6, fontsize=12, columnspacing=1.6)
    return save(fig, out_dir, "puct-selection")


# ---------------------------------------------------------------- main


def write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path.name


def generate(out_dir: Path) -> list[str]:
    inference, inference_sha = load_committed(INFERENCE_REPORT)
    diagnostic, diagnostic_sha = load_committed(DIAGNOSTIC_REPORT)
    inf, diag = inference_series(inference), diagnostic_series(diagnostic)
    written = chart_throughput(inf, out_dir) + chart_latency(inf, out_dir) + chart_dml(diag, out_dir)
    written.append(write_json(out_dir / "inference-plotted-values.json", {
        "note": "Every value drawn in inference-throughput, inference-latency and dml-session-reuse, copied from the source reports",
        "sources": {
            INFERENCE_REPORT: {"sha256LfNormalized": inference_sha},
            DIAGNOSTIC_REPORT: {"sha256LfNormalized": diagnostic_sha},
        },
        "inference": {rid: inf[rid] for rid, _, _ in BACKENDS},
        "dmlDiagnostic": {vid: diag[vid] for vid, _, _ in DIAG_VARIANTS},
    }))
    puct = load_puct()
    if puct is None:
        print(f"PUCT chart skipped: {PUCT_REPORT} is not in the working tree and commit {PUCT_COMMIT[:7]} is not available "
              "(fetch PR #5's branch, feat/webgpu-puct-selection, to draw it)", file=sys.stderr)
    else:
        report, sha, where = puct
        series = puct_series(report)
        written += chart_puct(series, where, out_dir)
        written.append(write_json(out_dir / "puct-plotted-values.json", {
            "note": "Every value drawn in puct-selection, copied from the PR #5 report",
            "source": {"path": PUCT_REPORT, "commit": PUCT_COMMIT, "sha256LfNormalized": sha},
            **series,
        }))
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="regenerate into a temporary folder and compare byte for byte")
    args = parser.parse_args()
    target = ROOT / FIGURES
    if not args.check:
        for name in generate(target):
            print(f"wrote {FIGURES}/{name}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        names = generate(Path(tmp))
        differ = [n for n in names if not (target / n).exists() or normalized_sha256((target / n).read_bytes()) != normalized_sha256((Path(tmp) / n).read_bytes())]
    for n in names:
        print(f"{'DIFFERS' if n in differ else 'same   '} {FIGURES}/{n}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
