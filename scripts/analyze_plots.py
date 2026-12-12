#!/usr/bin/env python3
"""Plots and tables for Project A2 from data/processed/.

    python -X utf8 scripts\\analyze_plots.py
    python -X utf8 scripts\\analyze_plots.py --l1-kb 32 --l2-kb 512 --l3-kb 4096   # per-core L1/L2, shared L3

Writes plots/*.png and data/processed/tables.md, data/processed/crossover.csv.
Cache sizes default to the AMD Athlon Gold 3150U (32 KiB L1d and 512 KiB L2 per core, 4 MiB L3);
change them if your CPU differs (see data/env/environment.txt).
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
PLOTS = os.path.join(ROOT, "plots")

# Fixed colour per kernel (colour follows the entity, never its rank).
COL = {"dense_naive": "#f2a600", "dense_scalar": "#257de0", "dense_simd_ikj": "#ee7fac", "dense_simd": "#f47230",
       "csr_scalar": "#00b894", "csr_simd": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2, "lines.markersize": 5, "figure.dpi": 120, "savefig.bbox": "tight"})

MD = []  # markdown output


def md(s=""):
    MD.append(s)


def table(df, floatfmt="{:.3g}"):
    cols = list(df.columns)
    md("| " + " | ".join(str(c) for c in cols) + " |")
    md("|" + "---|" * len(cols))
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if pd.isna(v):
                    cells.append("")
                elif float(v).is_integer() and abs(v) < 1e7:
                    cells.append(str(int(v)))
                else:
                    cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        md("| " + " | ".join(cells) + " |")
    md()


def save(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    fig.savefig(os.path.join(PLOTS, name))
    plt.close(fig)
    print("wrote plots/" + name)


def lab(kernel, threads):
    return f"{kernel} ({int(threads)}T)"


def tlabel(r):
    t = ""
    if r.get("tile", -1) not in (-1, None) and not pd.isna(r.get("tile", np.nan)) and r["tile"] >= 0:
        t = f" tile={int(r['tile'])}"
    return t


def machine(env):
    out = {}
    if env is None or env.empty:
        return out
    pk = env[env.kernel == "fma_peak"].set_index("threads")["gflops_useful"].to_dict()
    rd = env[env.kernel == "stream_read"].set_index("threads")["gbps_lo"].to_dict()
    tr = env[env.kernel == "stream_triad"].set_index("threads")["gbps_lo"].to_dict()
    out.update(peak=pk, read=rd, triad=tr)
    return out


def crossover(dens, ts, tref):
    """Density where the sparse time line crosses the constant dense time (log-log interpolation)."""
    d = np.asarray(dens, float)
    t = np.asarray(ts, float)
    o = np.argsort(d)
    d, t = d[o], t[o]
    if len(d) == 0:
        return np.nan, "no data"
    if t[0] >= tref:
        return np.nan, f"never (slower already at {100 * d[0]:.3g}%)"
    for i in range(1, len(d)):
        if t[i] >= tref:
            x0, x1 = math.log(d[i - 1]), math.log(d[i])
            y0, y1 = math.log(t[i - 1]), math.log(t[i])
            x = x0 + (math.log(tref) - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
            v = math.exp(x)
            return v, f"{100 * v:.3g}%"
    return np.nan, f"> {100 * d[-1]:.3g}% (faster at every tested density)"


# ----------------------------------------------------------------------------------------------
def plot_baselines(r):
    b = r[r.stage == "baseline"]
    if b.empty:
        return
    md("## 1. Correctness and single-thread baselines (512 x 512 x 512)")
    md("Every row below matched the reference result (`ok=1` in runs.csv) unless marked. "
       "`gflops_useful` counts only the multiply-adds that involve a nonzero; `dense-equivalent` divides 2MNK by the time.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    rows = []
    for ax, d in zip(axes, sorted(b.density_target.unique())):
        s = b[b.density_target == d].copy()
        s["label"] = s.apply(lambda x: x["kernel"] + tlabel(x), axis=1)
        ax.barh(s["label"], s["t_med_s"] * 1e3, color=[COL.get(k, INK2) for k in s.kernel], height=0.6)
        for y, (v, ok) in enumerate(zip(s["t_med_s"] * 1e3, s["ok"])):
            ax.text(v, y, f" {v:.3g} ms" + ("" if ok == 1 else "  WRONG"), va="center", fontsize=8, color=INK)
        ax.set_xscale("log")
        ax.set_title(f"density {100 * d:g}% (1 thread)", fontsize=10)
        ax.set_xlabel("time per multiply (ms, log)")
        ax.invert_yaxis()
        for _, x in s.iterrows():
            rows.append({"density": f"{100 * d:g}%", "kernel": x["label"], "time_ms": 1e3 * x.t_med_s,
                         "GFLOP/s useful": x.gflops_useful, "GFLOP/s dense-equiv": x.gflops_dense_equiv,
                         "rel err": x.rel_err, "ok": int(x.ok)})
    fig.suptitle("Fig. 1  Single-thread baselines: scalar vs SIMD, dense vs CSR", fontsize=11, y=1.03)
    save(fig, "01_baselines.png")
    table(pd.DataFrame(rows))


def plot_speedups(r):
    s = r[r.stage == "simd_threads"]
    if s.empty:
        return
    P = int(s.threads.max())
    md(f"## 2. SIMD and threading speedup (1024^3, threads up to {P} physical cores)")
    md("Speedup relative to the scalar single-thread version of the same family (dense or CSR).")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, d in zip(axes, sorted(s.density_target.unique())):
        x = s[s.density_target == d]
        labels, vals, cols = [], [], []
        for fam, sc, si in (("dense", "dense_scalar", "dense_simd"), ("csr", "csr_scalar", "csr_simd")):
            def t(k, th):
                q = x[(x.kernel == k) & (x.threads == th)]
                return q.t_med_s.min() if len(q) else np.nan
            base = t(sc, 1)
            for name, k, th in (("SIMD only", si, 1), (f"threads only ({P}T)", sc, P), (f"SIMD+{P}T", si, P)):
                sp = base / t(k, th)
                labels.append(f"{fam}: {name}")
                vals.append(sp)
                cols.append(COL[si] if "SIMD" in name else COL[sc])
                rows.append({"density": f"{100 * d:g}%", "family": fam, "variant": name, "speedup": sp,
                             "time_ms": 1e3 * t(k, th)})
            rows.append({"density": f"{100 * d:g}%", "family": fam, "variant": "scalar 1T (base)", "speedup": 1.0,
                         "time_ms": 1e3 * base})
        ax.bar(range(len(vals)), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}x", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_title(f"density {100 * d:g}%", fontsize=10)
        ax.set_ylabel("speedup over scalar 1 thread")
    # thread scaling inset table
    fig.suptitle("Fig. 2  Separate SIMD, threading and combined effects", fontsize=11, y=1.03)
    save(fig, "02_simd_thread_speedup.png")
    table(pd.DataFrame(rows))
    sc = s.pivot_table(index=["kernel", "density_target"], columns="threads", values="t_med_s").reset_index()
    md("Thread scaling (median time in ms):")
    for c in sc.columns[2:]:
        sc[c] = sc[c] * 1e3
    sc.columns = [str(c) if not isinstance(c, (int, np.integer)) else f"{c}T" for c in sc.columns]
    table(sc)


def best_tile(d):
    """For csr_simd several tile widths were measured; keep the fastest per configuration (the auto-tuned choice)."""
    keys = ["kernel", "M", "K", "N", "density_target", "threads", "structure", "part", "blayout"]
    return d.loc[d.groupby(keys)["t_med_s"].idxmin()]


def plot_density(r, mach):
    d = best_tile(r[r.stage == "density"])
    if d.empty:
        return
    sizes = sorted(d.M.unique())
    P = int(d.threads.max())
    md("## 3. Density break-even (square, uniform random sparsity)")
    md("Dense times do not depend on the density (zeros are multiplied like any other value), so each dense kernel was "
       "measured once per size and is drawn as a horizontal line. The crossover is where the CSR line meets it "
       "(log-log interpolation between the two neighbouring measured densities). For csr_simd the faster of "
       "tile width 0 (whole row) and 64 is used at each point; the `tile` column in runs.csv shows which.")
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 3.8), squeeze=False)
    xrows = []
    pairs = [("csr_scalar", 1, "dense_scalar", 1), ("csr_simd", 1, "dense_simd", 1), ("csr_simd", P, "dense_simd", P)]
    if P == 1:
        pairs = pairs[:2]
    for ax, n in zip(axes[0], sizes):
        x = d[d.M == n]
        for k, th, ls in (("csr_scalar", 1, "--"), ("csr_simd", 1, "--"), ("csr_simd", P, "-")):
            q = x[(x.kernel == k) & (x.threads == th)].sort_values("density_actual")
            if len(q):
                ax.plot(q.density_actual * 100, q.t_med_s * 1e3, ls, marker="o", color=COL[k], label=lab(k, th))
        for k, th, ls in (("dense_scalar", 1, "--"), ("dense_simd", 1, "--"), ("dense_simd", P, "-")):
            q = x[(x.kernel == k) & (x.threads == th)]
            if len(q):
                ax.axhline(q.t_med_s.min() * 1e3, ls=ls, color=COL[k], lw=1.5, label=lab(k, th))
        for sk, sth, dk, dth in pairs:
            q = x[(x.kernel == sk) & (x.threads == sth)]
            dd = x[(x.kernel == dk) & (x.threads == dth)]
            if q.empty or dd.empty:
                continue
            td = dd.t_med_s.min()
            v, txt = crossover(q.density_actual, q.t_med_s, td)
            # including a one-time dense->CSR conversion (single use)
            v2, txt2 = crossover(q.density_actual, q.t_med_s + q.conv_s, td)
            if not np.isnan(v):
                ax.plot([v * 100], [td * 1e3], marker="D", ms=8, color=COL[sk], mec="white", mew=2, zorder=5)
                ax.annotate(f"{100 * v:.2g}%", (v * 100, td * 1e3), textcoords="offset points", xytext=(4, 6),
                            fontsize=8, color=INK)
            xrows.append({"size": n, "sparse": lab(sk, sth), "dense": lab(dk, dth), "dense_ms": td * 1e3,
                          "crossover_density": txt, "crossover_incl_conversion": txt2, "crossover_value": v})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("density of A (% nonzero, log)")
        ax.set_ylabel("time per multiply (ms, log)")
        ax.set_title(f"{n} x {n} x {n}", fontsize=10)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Fig. 3  Dense vs CSR runtime across density; diamonds mark the break-even density", fontsize=11, y=1.03)
    save(fig, "03_density_breakeven.png")
    xr = pd.DataFrame(xrows)
    xr.to_csv(os.path.join(PROC, "crossover.csv"), index=False)
    table(xr.drop(columns=["crossover_value"]))

    # conversion cost and amortization (largest size, P threads)
    n = sizes[-1]
    x = d[d.M == n]
    dd = x[(x.kernel == "dense_simd") & (x.threads == P)]
    q = x[(x.kernel == "csr_simd") & (x.threads == P)].sort_values("density_actual")
    if len(dd) and len(q):
        td = dd.t_med_s.min()
        md(f"### Conversion cost (dense -> CSR, single thread) and amortization, {n}^3, {P} threads")
        md("`uses to amortize` = how many multiplications with the same A are needed before converting and using "
           "CSR beats staying dense: conv / (t_dense - t_csr). '-' means CSR is slower even without the conversion.")
        rows = []
        for _, z in q.iterrows():
            gain = td - z.t_med_s
            rows.append({"density": f"{100 * z.density_actual:.3g}%", "conv_ms": 1e3 * z.conv_s,
                         "csr_ms": 1e3 * z.t_med_s, "dense_ms": 1e3 * td, "conv / csr": z.conv_s / z.t_med_s,
                         "uses to amortize": (f"{math.ceil(z.conv_s / gain)}" if gain > 0 else "-")})
        table(pd.DataFrame(rows))


def plot_rect(r):
    d = best_tile(r[r.stage == "rect"])
    if d.empty:
        return
    md("## 4. Rectangular shapes")
    shapes = d[["M", "K", "N"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(1, len(shapes), figsize=(5 * len(shapes), 3.5), squeeze=False)
    rows = []
    for ax, (m, k, n) in zip(axes[0], shapes):
        x = d[(d.M == m) & (d.K == k) & (d.N == n)]
        th = int(x.threads.max())
        q = x[x.kernel == "csr_simd"].sort_values("density_actual")
        dd = x[x.kernel == "dense_simd"]
        ax.plot(q.density_actual * 100, q.t_med_s * 1e3, "-o", color=COL["csr_simd"], label=lab("csr_simd", th))
        if len(dd):
            td = dd.t_med_s.min()
            ax.axhline(td * 1e3, color=COL["dense_simd"], label=lab("dense_simd", th))
            v, txt = crossover(q.density_actual, q.t_med_s, td)
            v2, txt2 = crossover(q.density_actual, q.t_med_s + q.conv_s, td)
            if not np.isnan(v):
                ax.plot([v * 100], [td * 1e3], "D", ms=8, color=COL["csr_simd"], mec="white", mew=2)
                ax.annotate(f"{100 * v:.2g}%", (v * 100, td * 1e3), textcoords="offset points", xytext=(4, 6), fontsize=8)
            rows.append({"shape (MxKxN)": f"{m}x{k}x{n}", "threads": th, "dense_ms": td * 1e3, "crossover": txt,
                         "crossover incl. conversion": txt2})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"A {m}x{k}, B {k}x{n}", fontsize=10)
        ax.set_xlabel("density (% , log)")
        ax.set_ylabel("time (ms, log)")
        ax.legend(fontsize=7)
    fig.suptitle("Fig. 4  Break-even for rectangular problems", fontsize=11, y=1.03)
    save(fig, "04_rectangular.png")
    table(pd.DataFrame(rows))


def plot_workingset(r, caches):
    wd = r[r.tag == "ws_dense"]
    ws = r[r.tag == "ws_sparse"]
    if wd.empty and ws.empty:
        return
    md("## 5. Working-set transitions")
    l1, l2, l3 = caches
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for th, ls in ((1, "--"), (int(wd.threads.max()) if len(wd) else 1, "-")):
        q = wd[wd.threads == th].sort_values("bytes_lo")
        if len(q):
            ax.plot(q.bytes_lo / 1024, q.gflops_useful, ls, marker="o", color=COL["dense_simd"], label=lab("dense_simd", th))
    ax.set_xlabel("working set 4(MK+KN+MN) (KiB, log)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("dense_simd, square n x n x n", fontsize=10)
    ax2 = axes[1]
    for th, ls in ((1, "--"), (int(ws.threads.max()) if len(ws) else 1, "-")):
        q = ws[ws.threads == th].sort_values("N")
        if len(q):
            ax2.plot(q.B_MB * 1024, q.gflops_useful, ls, marker="o", color=COL["csr_simd"], label=lab("csr_simd", th))
    ax2.set_xlabel("size of dense B = 4*K*N (KiB, log); A 4096x4096 at 0.5%")
    ax2.set_ylabel("useful GFLOP/s")
    ax2.set_title("csr_simd, growing N", fontsize=10)
    for a in axes:
        a.set_xscale("log")
        for c, name in ((l1, "L1"), (l2, "L2"), (l3, "L3")):
            a.axvline(c, color=INK2, lw=0.8, ls=":")
            a.text(c, a.get_ylim()[1], f" {name}", color=INK2, fontsize=8, va="top")
        a.legend(fontsize=7, loc="lower left")
    fig.suptitle("Fig. 5  Throughput as the working set crosses L1 / L2 / L3 (per-core L1/L2, shared L3)", fontsize=11, y=1.03)
    save(fig, "05_working_set.png")
    if len(wd):
        t = wd[["M", "threads", "bytes_lo", "t_med_s", "gflops_useful"]].copy()
        t["working_set_KiB"] = t.bytes_lo / 1024
        t = t.drop(columns=["bytes_lo"]).rename(columns={"M": "n", "t_med_s": "time_s"})
        md("dense_simd:")
        table(t)
    if len(ws):
        t = ws[["N", "threads", "B_MB", "t_med_s", "gflops_useful", "gbps_lo"]].copy()
        t = t.rename(columns={"t_med_s": "time_s", "gbps_lo": "GB/s (compulsory bytes)"})
        md("csr_simd (A 4096x4096, 0.5%):")
        table(t)


def plot_roofline(r, mach):
    if not mach or not mach.get("peak") or not mach.get("read"):
        return
    pk, rd = mach["peak"], mach["read"]
    dens = best_tile(r[r.stage == "density"]) if len(r[r.stage == "density"]) else r[r.stage == "density"]
    if dens.empty:
        return
    P = int(dens.threads.max())
    tP = max([t for t in pk if t <= P] or pk)
    peak = pk[tP]
    bw = rd.get(tP, max(rd.values()))
    peak1 = pk.get(1, peak)
    md("## 6. Roofline")
    md(f"Measured FMA peak: {peak:.1f} GFLOP/s with {tP} threads ({peak1:.1f} with 1). "
       f"Measured read bandwidth: {bw:.1f} GB/s with {tP} threads. Ridge point: {peak / bw:.1f} FLOP/byte. "
       f"Scalar code can issue at most 1/8 of the SIMD peak (one float per FMA instead of eight): {peak / 8:.1f} GFLOP/s.")
    md("AI bounds for CSR: `ai_lo` = compulsory traffic (A, each needed row of B and C touched once: best case); "
       "`ai_hi`-traffic = every nonzero re-reads its B row from memory (no reuse: worst case). The true AI lies between.")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(peak, bw * ai), color=INK, lw=1.5, label=f"roof ({tP}T): {peak:.0f} GFLOP/s, {bw:.0f} GB/s")
    ax.plot(ai, np.minimum(peak / 8, bw * ai), color=INK2, lw=1, ls=":", label="scalar ceiling (peak/8)")
    n = int(dens.M.max())
    rows = []
    q = dens[(dens.M == n) & (dens.kernel == "csr_simd") & (dens.threads == P)].sort_values("density_actual")
    for _, z in q.iterrows():
        ax.plot([z.ai_hi, z.ai_lo], [z.gflops_useful] * 2, color=COL["csr_simd"], lw=1, alpha=0.6)
    ax.plot(q.ai_lo, q.gflops_useful, "o", color=COL["csr_simd"], label=f"csr_simd {P}T, {n}^3 (dot = best-case AI; line to worst-case)")
    for _, z in q.iloc[[0, len(q) // 2, -1]].iterrows():
        ax.annotate(f"{100 * z.density_actual:.2g}%", (z.ai_lo, z.gflops_useful), textcoords="offset points",
                    xytext=(5, -10), fontsize=8, color=INK)
    for _, z in q.iterrows():
        rows.append({"kernel": f"csr_simd {P}T", "density": f"{100 * z.density_actual:.3g}%", "ai_lo": z.ai_lo,
                     "ai_hi": z.ai_hi, "GFLOP/s": z.gflops_useful,
                     "% of roof at ai_lo": 100 * z.gflops_useful / min(peak, bw * z.ai_lo)})
    for k in ("dense_simd", "dense_scalar"):
        dd = dens[(dens.M == n) & (dens.kernel == k)]
        for th in sorted(dd.threads.unique()):
            z = dd[dd.threads == th].iloc[0]
            ax.plot([z.ai_lo], [z.gflops_useful], "s" if th == P else "^", ms=8, color=COL[k], label=lab(k, th))
            rows.append({"kernel": lab(k, th), "density": "-", "ai_lo": z.ai_lo, "ai_hi": z.ai_hi,
                         "GFLOP/s": z.gflops_useful, "% of roof at ai_lo": 100 * z.gflops_useful / min(peak, bw * z.ai_lo)})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (useful FLOP / byte, log)")
    ax.set_ylabel("achieved useful GFLOP/s (log)")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"Fig. 6  Roofline ({n}^3)", fontsize=11)
    save(fig, "06_roofline.png")
    table(pd.DataFrame(rows))


def plot_structure(r):
    s = r[r.stage == "structure"]
    if s.empty:
        return
    md("## 7. Sparsity structure and thread partitioning (csr_simd, 1%)")
    P = int(s.threads.max())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    rows = []
    structs = ["uniform", "banded", "powerlaw"]
    for i, st in enumerate(structs):
        for j, part in enumerate(["nnz", "rows"]):
            q = s[(s.structure == st) & (s.part == part)]
            t1 = q[q.threads == 1].t_med_s.min()
            tp = q[q.threads == P].t_med_s.min()
            rows.append({"structure": st, "partition": part, "1T_ms": 1e3 * t1, f"{P}T_ms": 1e3 * tp,
                         "speedup": t1 / tp, "GFLOP/s 1T": q[q.threads == 1].gflops_useful.max()})
    df = pd.DataFrame(rows)
    x = np.arange(len(structs))
    for j, (part, colr) in enumerate((("nnz", COL["csr_simd"]), ("rows", COL["csr_scalar"]))):
        q = df[df.partition == part]
        axes[0].bar(x + (j - 0.5) * 0.36, q["speedup"], width=0.34, color=colr, label=f"split by {part}")
        for xi, v in zip(x, q["speedup"]):
            axes[0].text(xi + (j - 0.5) * 0.36, v, f"{v:.2f}x", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(structs)
    axes[0].set_ylabel(f"speedup {P}T over 1T")
    axes[0].axhline(P, color=INK2, lw=0.8, ls=":")
    axes[0].legend(fontsize=7)
    axes[0].set_title("thread speedup by partitioning", fontsize=10)
    q = df[df.partition == "nnz"]
    axes[1].bar(x, q["GFLOP/s 1T"], width=0.5, color=COL["csr_simd"])
    for xi, v in zip(x, q["GFLOP/s 1T"]):
        axes[1].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(structs)
    axes[1].set_ylabel("useful GFLOP/s, 1 thread")
    axes[1].set_title("same nnz, different structure (locality of B rows)", fontsize=10)
    fig.suptitle("Fig. 7  Structure changes locality (banded) and load balance (power-law)", fontsize=11, y=1.03)
    save(fig, "07_structure.png")
    table(df)


def plot_tiling(r):
    td = r[r.tag == "tiling_dense"]
    tc = r[r.tag == "tiling_csr"]
    if td.empty and tc.empty:
        return
    md("## 8. Blocking / tile width")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for th, ls in ((1, "--"), (int(td.threads.max()) if len(td) else 1, "-")):
        q = td[td.threads == th].sort_values("dtile")
        if len(q):
            xs = [str(int(v)) if v > 0 else "none" for v in q.dtile]
            axes[0].plot(xs, q.gflops_useful, ls, marker="o", color=COL["dense_simd"], label=lab("dense_simd", th))
    axes[0].set_xlabel("cache block KC = NC (floats); 'none' = no cache blocking")
    axes[0].set_ylabel("GFLOP/s")
    axes[0].legend(fontsize=7)
    axes[0].set_title("dense GEMM blocking, 1024^3", fontsize=10)
    shapes = tc[["M", "N", "density_target"]].drop_duplicates().values.tolist()
    colors = ["#6a4ce2", "#00b894", "#f2a600"]
    for (m, n, d), c in zip(shapes, colors):
        q = tc[(tc.M == m) & (tc.N == n) & (tc.density_target == d)].sort_values("tile")
        xs = [str(int(v)) if v > 0 else "row" for v in q.tile]
        axes[1].plot(xs, q.gflops_useful, "-o", color=c, label=f"{m}x{m}, N={n}, {100 * d:g}%")
    axes[1].set_xlabel("SpMM column tile width in registers ('row' = whole C row in memory)")
    axes[1].set_ylabel("useful GFLOP/s (1T)")
    axes[1].legend(fontsize=7)
    axes[1].set_title("CSR SpMM inner-loop tile width", fontsize=10)
    fig.suptitle("Fig. 8  Effect of tiling", fontsize=11, y=1.03)
    save(fig, "08_tiling.png")
    t = pd.concat([td, tc])[["tag", "M", "N", "density_target", "threads", "dtile", "tile", "t_med_s", "gflops_useful"]]
    table(t)


def plot_pitfalls(r):
    lay = r[r.stage == "layout"]
    av = r[r.stage == "autovec"]
    smt = r[r.stage == "smt"]
    if lay.empty and av.empty and smt.empty:
        return
    md("## 9. Pitfalls / negative results")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    rows = []
    if len(lay):
        labels, vals, cols = [], [], []
        for k in ("dense_naive", "csr_scalar"):
            for bl in ("row", "col"):
                q = lay[(lay.kernel == k) & (lay.blayout == bl)]
                if len(q):
                    labels.append(f"{k}\nB {bl}-major")
                    vals.append(q.t_med_s.min() * 1e3)
                    cols.append(COL[k])
                    rows.append({"experiment": "B layout", "case": f"{k}, B {bl}-major, {int(q.M.iloc[0])}^3",
                                 "time_ms": vals[-1], "GFLOP/s": q.gflops_useful.max()})
        axes[0].bar(range(len(vals)), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            axes[0].text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
        axes[0].set_xticks(range(len(vals)))
        axes[0].set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
        axes[0].set_ylabel("time (ms)")
        axes[0].set_title("layout of B (1 thread)", fontsize=10)
    if len(av):
        labels, vals, cols = [], [], []
        for k in ("dense_scalar", "csr_scalar", "dense_simd"):
            for tag, nm in (("autovec_off", "no auto-vec"), ("autovec_O3", "-O3 auto-vec")):
                q = av[(av.kernel == k) & (av.tag == tag)]
                if len(q):
                    labels.append(f"{k}\n{nm}")
                    vals.append(q.gflops_useful.max())
                    cols.append(COL[k])
                    rows.append({"experiment": "compiler auto-vectorization", "case": f"{k}, {nm}",
                                 "time_ms": 1e3 * q.t_med_s.min(), "GFLOP/s": vals[-1]})
        axes[1].bar(range(len(vals)), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            axes[1].text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
        axes[1].set_xticks(range(len(vals)))
        axes[1].set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
        axes[1].set_ylabel("useful GFLOP/s")
        axes[1].set_title("is the 'scalar' baseline really scalar?", fontsize=10)
    if len(smt):
        labels, vals, cols = [], [], []
        for (k, d), g in smt.groupby(["kernel", "density_target"]):
            t1 = g[g.threads == 1].t_med_s.min()
            for th, pin in sorted(set(zip(g.threads, g.pin))):
                q = g[(g.threads == th) & (g.pin == pin)]
                sp = t1 / q.t_med_s.min()
                name = f"{th}T {pin}" if th > 1 else "1T"
                labels.append(f"{k} {100 * d:g}%\n{name}")
                vals.append(sp)
                cols.append(COL[k])
                rows.append({"experiment": "SMT / pinning", "case": f"{k} {100 * d:g}%, {name}",
                             "time_ms": 1e3 * q.t_med_s.min(), "GFLOP/s": q.gflops_useful.max(), "speedup": sp})
        axes[2].bar(range(len(vals)), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            axes[2].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        axes[2].set_xticks(range(len(vals)))
        axes[2].set_xticklabels(labels, fontsize=5.5, rotation=90)
        axes[2].set_ylabel("speedup over 1 thread")
        axes[2].set_title("2 cores vs 2 SMT siblings vs all logical", fontsize=10)
    fig.suptitle("Fig. 9  Cases where an 'optimization' does not help", fontsize=11, y=1.03)
    save(fig, "09_pitfalls.png")
    table(pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1-kb", type=float, default=32)
    ap.add_argument("--l2-kb", type=float, default=512)
    ap.add_argument("--l3-kb", type=float, default=4096)
    a = ap.parse_args()
    runs_path = os.path.join(PROC, "runs.csv")
    if not os.path.exists(runs_path):
        raise SystemExit("data/processed/runs.csv missing - run scripts/parse_results.py first")
    r = pd.read_csv(runs_path)
    envp = os.path.join(PROC, "env.csv")
    env = pd.read_csv(envp) if os.path.exists(envp) and os.path.getsize(envp) > 0 else None
    mach = machine(env)
    md("# Tables generated by analyze_plots.py")
    md()
    if mach:
        md("## 0. Machine ceilings (measured by spmm_bench --peak / --stream)")
        rows = [{"threads": t, "FMA peak GFLOP/s": mach["peak"].get(t, np.nan),
                 "read GB/s": mach["read"].get(t, np.nan), "triad GB/s": mach["triad"].get(t, np.nan)}
                for t in sorted(mach["peak"])]
        table(pd.DataFrame(rows))
    bad = r[r.ok != 1]
    md(f"Correctness: {len(r) - len(bad)} of {len(r)} measured configurations matched the reference "
       f"(max relative error {r.rel_err.max():.2e}).")
    md()
    for f in (plot_baselines, plot_speedups):
        f(r)
    plot_density(r, mach)
    plot_rect(r)
    plot_workingset(r, (a.l1_kb, a.l2_kb, a.l3_kb))
    plot_roofline(r, mach)
    plot_structure(r)
    plot_tiling(r)
    plot_pitfalls(r)
    with open(os.path.join(PROC, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(MD) + "\n")
    print("wrote data/processed/tables.md")


if __name__ == "__main__":
    main()
