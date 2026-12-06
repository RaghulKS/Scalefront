"""Static report: PNG plots + one HTML page generated ONLY from raw result files on disk.

Inputs (all optional; missing inputs render an explicit "pending validation" section, never placeholders):
    <results>/<suite>/suite_summary.json         from `scalefront benchmark`
    <results>/<suite>/<variant>/rep*/metrics.jsonl
    <results>/comm/*.json                         from `scalefront comm`
    <results>/recovery/*.json                     from scripts/recovery_experiment.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

# Reference categorical palette (validated; fixed order, never cycled) + chart chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.figsize": (6.4, 3.8),
            "figure.dpi": 130,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "font.size": 9,
            "lines.linewidth": 2,
            "lines.markersize": 6,
        }
    )
    return plt


def _save(fig, out: Path, name: str, note: str) -> str:
    fig.text(0.01, 0.01, note, fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / name)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return name


def _ctx(v: dict[str, Any]) -> str:
    return f"{v.get('device', '?')}, {v.get('precision', '?')}, {v.get('global_batch_tokens', '?')} tok/step"


def plot_suite(suite: dict[str, Any], out: Path) -> list[str]:
    plt = _plt()
    vs = {k: v for k, v in suite["variants"].items() if v.get("n_ok")}
    if not vs:
        return []
    imgs: list[str] = []
    name = suite["suite"]
    first = next(iter(vs.values()))
    note = (
        f"suite={name}; bars = median of {suite.get('repeats', 1)} repeats, whiskers = min/max; {_ctx(first)}"
    )

    if suite.get("scaling"):
        note = note.replace("bars = median", "points = median").replace(", whiskers = min/max", "")
        pts = sorted(vs.values(), key=lambda v: v["world_size"])
        n = [p["world_size"] for p in pts]
        tps = [p["tokens_per_s"]["median"] for p in pts]
        fig, ax = plt.subplots()
        ax.plot(n, tps, marker="o", color=SERIES[0], label="measured")
        ax.plot(n, [tps[0] * k / n[0] for k in n], ls="--", color=INK2, lw=1, label="ideal linear")
        ax.set(
            title=f"{name}: throughput vs GPUs ({suite['scaling']} scaling)",
            xlabel="GPUs",
            ylabel="tokens / s (global)",
            xticks=n,
        )
        ax.legend()
        imgs.append(_save(fig, out, f"{name}_throughput.png", note))
        fig, ax = plt.subplots()
        ax.plot(
            n, [p.get("speedup", float("nan")) for p in pts], marker="o", color=SERIES[0], label="measured"
        )
        ax.plot(n, n, ls="--", color=INK2, lw=1, label="ideal")
        ax.set(title=f"{name}: speedup vs 1 GPU", xlabel="GPUs", ylabel="speedup (x)", xticks=n)
        ax.legend()
        imgs.append(_save(fig, out, f"{name}_speedup.png", note))
        fig, ax = plt.subplots()
        ax.plot(
            n, [100 * p.get("scaling_efficiency", float("nan")) for p in pts], marker="o", color=SERIES[0]
        )
        ax.axhline(100, ls="--", color=INK2, lw=1)
        ax.set(
            title=f"{name}: scaling efficiency",
            xlabel="GPUs",
            ylabel="efficiency (%)",
            xticks=n,
            ylim=(0, 110),
        )
        imgs.append(_save(fig, out, f"{name}_efficiency.png", note))
        return imgs

    allv = suite["variants"]  # failed/OOM variants stay on the chart, labelled, never silently dropped
    labels = list(allv)
    for key, ylabel, fname in (
        ("tokens_per_s", "tokens / s (global)", "throughput"),
        ("peak_mem_allocated_gib", "peak allocated memory per GPU (GiB)", "memory"),
    ):
        stats = [(allv[k].get(key) or {}) if allv[k].get("n_ok") else {} for k in labels]
        if not any(s.get("n") for s in stats):
            continue
        med = [s.get("median", 0) for s in stats]
        lo = [m - s.get("min", m) for m, s in zip(med, stats, strict=True)]
        hi = [s.get("max", m) - m for m, s in zip(med, stats, strict=True)]
        fig, ax = plt.subplots(figsize=(max(6.4, 0.9 * len(labels)), 3.8))
        ax.bar(
            labels,
            med,
            color=SERIES[0],
            width=0.6,
            edgecolor="white",
            linewidth=2,
            yerr=[lo, hi],
            error_kw={"ecolor": INK2, "capsize": 3, "elinewidth": 1},
        )
        for i, k in enumerate(labels):
            if not allv[k].get("n_ok"):
                status = "/".join(sorted(set(allv[k].get("statuses") or ["n/a"]))).upper()
                ax.annotate(status, (i, 0), xytext=(0, 4), textcoords="offset points", ha="center", color=INK)
        ax.set(title=f"{name}: {fname}", ylabel=ylabel)
        ax.tick_params(axis="x", rotation=20)
        imgs.append(_save(fig, out, f"{name}_{fname}.png", note))

    phases = ["data_wait_host", "h2d", "forward", "backward", "optimizer"]
    # only runs with timing=breakdown have forward/backward phases; basic timing records data wait only
    with_ph = [k for k in vs if "forward" in (vs[k].get("phases_s_per_step") or {})]
    if with_ph:
        fig, ax = plt.subplots(figsize=(max(6.4, 0.9 * len(with_ph)), 3.8))
        bottom = [0.0] * len(with_ph)
        for i, ph in enumerate(phases):
            vals = [1e3 * vs[k]["phases_s_per_step"].get(ph, 0.0) for k in with_ph]
            ax.bar(
                with_ph,
                vals,
                bottom=bottom,
                color=SERIES[i],
                label=ph,
                width=0.6,
                edgecolor="white",
                linewidth=2,
            )
            bottom = [b + v for b, v in zip(bottom, vals, strict=True)]
        ax.set(title=f"{name}: step-time breakdown (rep 0, CUDA events)", ylabel="ms per optimizer step")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25))
        imgs.append(_save(fig, out, f"{name}_breakdown.png", note))
    return imgs


def plot_scaling_summary(suites: list[dict[str, Any]], out: Path) -> list[str]:
    """All scaling suites on one efficiency chart (one series per suite, fixed color order)."""
    suites = [s for s in suites if s.get("scaling") and any(v.get("n_ok") for v in s["variants"].values())]
    if len(suites) < 2:
        return []
    plt = _plt()
    fig, ax = plt.subplots()
    gpus: set[int] = set()
    for i, s in enumerate(suites):
        pts = sorted((v for v in s["variants"].values() if v.get("n_ok")), key=lambda v: v["world_size"])
        n = [p["world_size"] for p in pts]
        gpus |= set(n)
        eff = [100 * p.get("scaling_efficiency", float("nan")) for p in pts]
        ax.plot(n, eff, marker="o", color=SERIES[i], label=f"{s['suite']} ({s['scaling']})")
    ax.axhline(100, ls="--", color=INK2, lw=1)
    ax.set(
        title="Scaling efficiency: all scaling suites",
        xlabel="GPUs",
        ylabel="efficiency (%)",
        xticks=sorted(gpus),
        ylim=(0, 110),
    )
    ax.legend(loc="lower left")
    pts0 = next(v for v in suites[0]["variants"].values() if v.get("n_ok"))
    note = f"medians of repeats; efficiency = tok/s / (N x 1-GPU tok/s); {pts0.get('device', '?')}"
    return [_save(fig, out, "scaling_summary_efficiency.png", note)]


def _curves(variant_dir: Path) -> tuple[list[dict], list[dict]]:
    f = variant_dir / "rep0" / "metrics.jsonl"
    if not f.exists():
        return [], []
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return [r for r in rows if r["kind"] == "train"], [r for r in rows if r["kind"] == "eval"]


def plot_convergence(suite_dir: Path, suite: dict[str, Any], out: Path) -> list[str]:
    plt = _plt()
    imgs = []
    name = suite["suite"]
    curves = {k: _curves(suite_dir / k) for k, v in suite["variants"].items() if v.get("n_ok")}
    if not curves:
        return []
    for xkey, xlabel, fname in (
        ("step", "optimizer step", "step"),
        ("tokens_seen", "tokens processed", "tokens"),
        ("train_time_s", "training wall-clock (s, excl. eval/ckpt)", "time"),
    ):
        fig, ax = plt.subplots()
        for i, (label, (_, ev)) in enumerate(curves.items()):
            if ev:
                ax.plot([e[xkey] for e in ev], [e["val_loss"] for e in ev], color=SERIES[i % 8], label=label)
        ax.set(
            title=f"{name}: validation loss vs {fname}", xlabel=xlabel, ylabel="validation loss (nats/token)"
        )
        if fname == "time":
            ax.set_xscale("log")  # runs differ >10x in speed; log keeps the fast ones readable
        ax.legend()
        imgs.append(_save(fig, out, f"{name}_val_vs_{fname}.png", f"suite={name}; rep 0 of each variant"))
    fig, ax = plt.subplots()
    for i, (label, (tr, _)) in enumerate(curves.items()):
        ax.plot([r["step"] for r in tr], [r["loss"] for r in tr], color=SERIES[i % 8], label=label, lw=1.2)
    ax.set(title=f"{name}: training loss", xlabel="optimizer step", ylabel="train loss (nats/token)")
    ax.legend()
    imgs.append(_save(fig, out, f"{name}_train_loss.png", f"suite={name}; rep 0 of each variant"))
    return imgs


def plot_comm(files: list[Path], out: Path) -> list[str]:
    plt = _plt()
    imgs = []
    for f in files:
        d = json.loads(f.read_text())
        ops = sorted({r["op"] for r in d["results"]})
        fig, ax = plt.subplots()
        for i, op in enumerate(ops):
            rs = [r for r in d["results"] if r["op"] == op]
            ax.plot(
                [r["bytes"] / 2**20 for r in rs],
                [r["busbw_gbps"] for r in rs],
                marker="o",
                color=SERIES[i],
                label=op,
            )
        ax.set_xscale("log", base=2)
        gpus = (d.get("meta", {}).get("gpus") or ["?"])[0]
        ax.set(
            title=f"{d['backend']} bus bandwidth: {d['world_size']} ranks / {d['num_nodes']} node(s)",
            xlabel="message size (MiB)",
            ylabel="bus bandwidth (GB/s)",
        )
        ax.legend()
        imgs.append(
            _save(fig, out, f"comm_{f.stem}.png", f"{gpus}; busbw per nccl-tests convention; {f.name}")
        )
    return imgs


def _table(rows: list[list[Any]], head: list[str]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _fmt(x: Any, nd: int = 1) -> str:
    return "-" if x is None else (f"{x:,.{nd}f}" if isinstance(x, float) else str(x))


def _sci(x: Any) -> str:
    return "-" if x is None else f"{x:.2e}"


HEAD = [
    "variant",
    "GPUs",
    "ok",
    "status",
    "median tok/s",
    "min-max tok/s",
    "peak GiB/GPU",
    "MFU (est.)",
    "scaling eff.",
    "val loss",
    "overrides",
]


def build_report(results: str | Path, out: str | Path) -> Path:
    results, out = Path(results), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []
    md: list[str] = ["# Benchmark results (generated by `scalefront report`; do not edit)\n"]
    meta_seen: dict[str, Any] | None = None
    all_suites = [json.loads(f.read_text()) for f in sorted(results.glob("*/suite_summary.json"))]
    summary_imgs = plot_scaling_summary(all_suites, out)
    if summary_imgs:
        sections.append("<h2>Scaling overview</h2>" + "".join(f'<img src="{i}">' for i in summary_imgs))
    for sf in sorted(results.glob("*/suite_summary.json")):
        suite = json.loads(sf.read_text())
        imgs = (
            plot_convergence(sf.parent, suite, out) if suite["suite"].startswith("convergence") else []
        ) + plot_suite(suite, out)
        rows = []
        for k, v in suite["variants"].items():
            t, m = v.get("tokens_per_s", {}), v.get("peak_mem_allocated_gib", {})
            rows.append(
                [
                    k,
                    v.get("world_size", v["nproc"]),
                    f"{v['n_ok']}/{v['n_total']}",
                    ",".join(map(str, v["statuses"])),
                    _fmt(t.get("median"), 0),
                    _fmt(t.get("min"), 0) + " - " + _fmt(t.get("max"), 0),
                    _fmt(m.get("median"), 2),
                    _fmt((v.get("mfu_est") or {}).get("median"), 3),
                    _fmt(v.get("scaling_efficiency"), 3),
                    _fmt((v.get("final_val_loss") or {}).get("median"), 3),
                    " ".join(v["set"]),
                ]
            )
        md += [f"\n## {suite['suite']}\n", "| " + " | ".join(HEAD) + " |", "|---" * len(HEAD) + "|"]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        for sj in sf.parent.glob("*/rep0/summary.json"):
            meta_seen = meta_seen or json.loads(sj.read_text()).get("meta")
        sections.append(
            f"<h2>{html.escape(suite['suite'])}</h2>"
            + "".join(f'<img src="{i}">' for i in imgs)
            + _table(rows, HEAD)
        )
    comm = sorted((results / "comm").glob("*.json"))
    if comm:
        sections.append(
            "<h2>Collective bandwidth</h2>" + "".join(f'<img src="{i}">' for i in plot_comm(comm, out))
        )
    prof = sorted((results / "profile").glob("*/profile_summary_rank*.json"))
    if prof:
        phead = ["run", "rank", "NCCL kernel ms", "compute kernel ms", "overlapped ms", "exposed comm ms"]
        phead += ["overlap fraction"]
        prows = []
        for f in prof:
            o = json.loads(f.read_text())["overlap"]
            prows.append([f.parent.name, f.stem.rsplit("rank", 1)[1]])
            prows[-1] += [_fmt(o[k]) for k in ("comm_kernel_ms", "compute_kernel_ms", "overlap_ms")]
            prows[-1] += [_fmt(o["exposed_comm_ms"]), _fmt(o["overlap_fraction"], 2)]
        sections.append("<h2>Communication/compute overlap (profiler traces)</h2>" + _table(prows, phead))
        md += ["\n## profile overlap\n", "| " + " | ".join(phead) + " |", "|---" * len(phead) + "|"]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in prows]
    rec = [json.loads(f.read_text()) for f in sorted((results / "recovery").glob("*.json"))]
    if rec:
        rhead = ["strategy", "GPUs", "ckpt MiB", "write s (median)", "read s", "lost steps", "max abs dw"]
        rhead += ["max abs dw, rerun (noise)", "bitwise", "auto-restart ok", "auto-restart overhead s"]
        rrows = [
            [
                d["strategy"],
                d["nproc"],
                _fmt(d["checkpoint_bytes"] / 2**20, 0),
                _fmt(sorted(d["checkpoint_write_s"])[len(d["checkpoint_write_s"]) // 2], 2),
                _fmt(d["checkpoint_read_s"], 2),
                d["lost_steps"],
                f"{d['max_abs_weight_diff']:.2e}",
                _sci(d.get("noise_floor_max_abs_weight_diff")),
                d["bitwise_identical"],
                d["auto_restart_ok"],
                _fmt(d["auto_restart_overhead_s"], 1),
            ]
            for d in rec
        ]
        sections.append("<h2>Checkpoint and recovery</h2>" + _table(rrows, rhead))
        md += ["\n## recovery\n", "| " + " | ".join(rhead) + " |", "|---" * len(rhead) + "|"]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rrows]
    if not sections:
        sections.append(
            "<h2>Pending hardware validation</h2><p>No result files found under "
            f"<code>{html.escape(str(results))}</code>. Nothing is plotted until real runs exist.</p>"
        )
    if meta_seen:
        sections.append(
            "<h2>Hardware / software</h2>" + _table([[k, v] for k, v in meta_seen.items()], ["key", "value"])
        )
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Scalefront benchmark report</title>
<style>body{{font:14px system-ui,sans-serif;color:{INK};max-width:1100px;margin:2em auto;
padding:0 1em;background:#f9f9f9}}
img{{max-width:49%;background:#fff;margin:4px 0}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0 24px;background:#fff}}
td,th{{border:1px solid {GRID};padding:3px 6px;text-align:left}}th{{color:{INK2}}}
code,pre{{font-size:12px}}</style></head>
<body><h1>Scalefront benchmark report</h1>
<p>Generated by <code>scalefront report</code> from raw files in <code>{html.escape(str(results))}</code>.
MFU is an <em>estimate</em> (6N+12LdT FLOPs/token vs datasheet dense peak), not a hardware counter.
Engineering analysis and limitations: <code>docs/engineering-report.md</code>.</p>
{"".join(sections)}</body></html>"""
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
