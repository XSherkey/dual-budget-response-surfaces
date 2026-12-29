import os, csv, statistics
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pathlib import Path
ROOT = Path(__file__).resolve().parent
CLOUD = ROOT / "reference"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.45,
})

def read_csv(name):
    with open(os.path.join(CLOUD, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def med(xs):
    return statistics.median(xs)

def make_fig1():
    fig, ax = plt.subplots(figsize=(7.1, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6F9", ec="#2C3E50", lw=0.9, fs=7.5, bold=False, tc="#111111"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=tc)

    def arrow(x1, y1, x2, y2, col="#34495E", ls="-", lw=1.0):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            arrowstyle="-|>,head_length=4.5,head_width=2.5",
                            color=col, linestyle=ls, linewidth=lw)
        ax.add_patch(a)

    ax.text(2.45, 3.22, "(a) Value-Witness Decoupled Balanced Tree (VW-Dyn)", ha="center", fontsize=8.4, fontweight="bold")
    box(1.55, 2.40, 1.85, 0.56, "Root (nid=R)\ntable: unique (k,b,-v)\n(left_nid, right_nid, idx)", fc="#E8F1FA", ec="#1F618D", bold=True, fs=6.8)
    box(0.20, 1.35, 1.92, 0.56, "Internal u (nid=u)\nOld table == New table\n(Early-Stop: 0 ancestor conv.)", fc="#E9F7EF", ec="#1E8449", fs=6.7)
    box(2.75, 1.35, 1.88, 0.56, "Internal v (nid=v)\nTable changed\n(Parallel LPT Re-merge)", fc="#FEF5E7", ec="#B9770E", fs=6.7)
    box(0.08, 0.22, 1.06, 0.58, "Leaf c1\nWitness-only\nCOW swap", fc="#D4EFDF", ec="#1E8449", fs=6.6)
    box(1.24, 0.22, 1.00, 0.58, "Leaf c2\nUnchanged\n(reused)", fc="#F4F6F9", ec="#7F8C8D", fs=6.6)
    box(2.55, 0.22, 1.06, 0.58, "Leaf c3\nCoord delta\n(value dirty)", fc="#FDEBD0", ec="#B9770E", fs=6.6)
    box(3.71, 0.22, 1.00, 0.58, "Leaf c4\nUnchanged\n(reused)", fc="#F4F6F9", ec="#7F8C8D", fs=6.6)

    arrow(0.61, 0.82, 0.90, 1.33, col="#1E8449", lw=1.1)
    arrow(1.74, 0.82, 1.45, 1.33, col="#7F8C8D", ls="--", lw=0.8)
    arrow(3.08, 0.82, 3.35, 1.33, col="#B9770E", lw=1.1)
    arrow(4.21, 0.82, 3.95, 1.33, col="#7F8C8D", ls="--", lw=0.8)
    arrow(1.16, 1.93, 2.05, 2.38, col="#1E8449", ls=":", lw=1.1)
    ax.text(1.30, 2.22, "STOP", fontsize=6.5, fontweight="bold", color="#1E8449",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#1E8449", lw=0.6))
    arrow(3.69, 1.93, 2.85, 2.38, col="#B9770E", lw=1.2)

    ax.plot([4.95, 4.95], [0.15, 3.25], color="#BDC3C7", ls="--", lw=0.8)

    ax.text(7.50, 3.22, "(b) Snapshot Indirection & Lazy Witness Rebinding", ha="center", fontsize=8.4, fontweight="bold")
    box(5.18, 2.38, 2.18, 0.58, "Global witness_epoch / value_ver\nepoch +1 on every update;\nvalue_ver +1 only if root changes", fc="#F4ECF7", ec="#6C3483", bold=True, fs=6.8)
    box(7.62, 2.38, 2.25, 0.58, "Response Cache Policy\nValue cache: keyed by value_ver;\nWitness cache: keyed by\n(K, B, witness_epoch)", fc="#FDEDEC", ec="#922B21", fs=6.5)
    box(5.18, 1.28, 4.69, 0.68, "Logical Node Table:  current_nodes[nid]\nParent stores ONLY (child_nid, row_idx) -- never direct child object pointers\nUpdate installs fresh node via Copy-on-Write slot swap at current_nodes[nid]", fc="#EBF5FB", ec="#2471A3", fs=6.8)
    box(5.18, 0.22, 2.18, 0.62, "query_value(K, B)\nBinary search root rows\n-> (V_eps, epoch)", fc="#F8F9F9", ec="#2C3E50", fs=6.7)
    box(7.62, 0.22, 2.25, 0.62, "query(K, B) -> Witness\nWalk current_nodes[nid]\n-> fresh executable plan", fc="#E9F7EF", ec="#1E8449", bold=True, fs=6.7)

    arrow(7.38, 2.67, 7.60, 2.67, col="#6C3483", lw=1.0)
    arrow(6.27, 2.36, 6.27, 1.98, col="#2471A3", lw=1.0)
    arrow(6.27, 1.26, 6.27, 0.86, col="#2C3E50", lw=1.0)
    arrow(8.75, 1.26, 8.75, 0.86, col="#1E8449", lw=1.1)

    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig_vwdyn_arch.pdf"), bbox_inches="tight")
    plt.close(fig)

def make_fig2():
    rows = read_csv("fptas_baseline_cloud.csv")
    by = defaultdict(list)
    by_r = defaultdict(list)
    for r in rows:
        by[(r["series"], r["order"], int(r["q"]), r["mode"])].append(float(r["service_ms"]))
        by_r[(r["series"], r["order"], int(r["q"]), r["mode"])].append(float(r["over_FB"]))

    series_list = ["PAI-5min", "Corr40_d1", "Ultra80_d1", "Hetero120_d1", "Corr120_d1"]
    labels = ["PAI-5m", "Corr40", "Ultra80", "Hetero120", "Corr120"]
    x = np.arange(len(series_list))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45))

    w = 0.26
    fb = [med(by[(s, "row-serpentine", 1024, "FB")]) for s in series_list]
    ex = [med(by[(s, "row-serpentine", 1024, "Exact-DP")]) for s in series_list]
    pq = [med(by[(s, "row-serpentine", 1024, "Per-Query FPTAS")]) for s in series_list]
    pq_r = [med(by_r[(s, "row-serpentine", 1024, "Per-Query FPTAS")]) for s in series_list]

    ax1.bar(x - w, fb, w, label="Compiled Approx-Index (Static-Bal)", color="#1F77B4", edgecolor="black", lw=0.4)
    ax1.bar(x, ex, w, label="Exact-DP", color="#2CA02C", edgecolor="black", lw=0.4)
    ax1.bar(x + w, pq, w, label="Per-Query FPTAS (32c)", color="#D62728", edgecolor="black", lw=0.4)
    for i in range(len(series_list)):
        ax1.text(x[i] + w, pq[i] * 1.18, f"{pq_r[i]:.0f}x", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#922B21")
    ax1.set_yscale("log")
    ax1.set_ylim(5, 2.5e6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("1,024-Query Service Time (ms)")
    ax1.set_title("(a) Diverse Row-Serpentine Sweep (32 Cores)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.9)

    w2 = 0.22
    fb_z = [med(by[(s, "zipf", 1024, "FB")]) for s in series_list]
    mpq_z = [med(by[(s, "zipf", 1024, "Memoized Per-Query FPTAS")]) for s in series_list]
    mpq_r = [med(by[(s, "repeat", 1024, "Memoized Per-Query FPTAS")]) for s in series_list]

    ax2.bar(x - w2, fb_z, w2, label="Compiled Approx-Index (Static-Bal)", color="#1F77B4", edgecolor="black", lw=0.4)
    ax2.bar(x, mpq_r, w2, label="Memoized PQ-FPTAS (Repeat)", color="#FF7F0E", edgecolor="black", lw=0.4)
    ax2.bar(x + w2, mpq_z, w2, label="Memoized PQ-FPTAS (Zipf)", color="#9467BD", edgecolor="black", lw=0.4)
    for i in range(len(series_list)):
        rz = med(by_r[(series_list[i], "zipf", 1024, "Memoized Per-Query FPTAS")])
        ax2.text(x[i] + w2, mpq_z[i] * 1.18, f"{rz:.1f}x", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#5B2C6F")
    ax2.set_yscale("log")
    ax2.set_ylim(5, 6e4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("1,024-Query Service Time (ms)")
    ax2.set_title("(b) Repetitive Streams vs. Memoized PQ-FPTAS")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_fptas_compare.pdf"), bbox_inches="tight")
    plt.close(fig)

def make_fig3():
    sp = read_csv("speedups_cloud.csv")
    by_sp = defaultdict(list)
    for r in sp:
        if r["event"] == "true" and r["mode"] == "FB":
            by_sp[r["series"]].append(float(r["over_vw"]))

    sc = read_csv("scaling_cloud.csv")
    by_sc = defaultdict(list)
    for r in sc:
        by_sc[(r["series"], int(r["threads"]), r["mode"])].append(float(r["t1_over_tp"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45))
    ds_all = [1, 2, 4, 8, 16]
    ds_160 = [1, 4, 16]
    styles = [
        ("Hetero120", ds_all, "-o", "#1F77B4"),
        ("Hetero160", ds_160, "--s", "#17BECF"),
        ("Ultra80", ds_all, "-^", "#2CA02C"),
        ("Corr40", ds_all, "-D", "#FF7F0E"),
        ("Corr120", ds_all, "-v", "#D62728"),
        ("Corr160", ds_160, "--P", "#9467BD"),
    ]
    for name, dlist, fmt, col in styles:
        ys = [med(by_sp[f"{name}_d{d}"]) for d in dlist]
        ax1.plot(dlist, ys, fmt, color=col, lw=1.35, ms=4.2, label=name)
    ax1.axhline(1.0, color="#7F8C8D", ls=":", lw=0.9)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ds_all)
    ax1.set_xticklabels([str(d) for d in ds_all])
    ax1.set_xlabel("Changed Clusters per Epoch (d)")
    ax1.set_ylabel("Update Speedup (Static-Bal / VW-Dyn)")
    ax1.set_title("(a) Dynamic Update Speedup Across Churn (32 Cores)")
    ax1.grid(True)
    ax1.legend(ncol=2, loc="upper right", fontsize=6.7, frameon=True, framealpha=0.9)

    ps = [1, 4, 16, 32]
    ax2.plot(ps, ps, ":", color="#7F8C8D", lw=0.9, label="Ideal linear")
    sc_styles = [
        ("Corr120_d1", "NB-VW", "-o", "#D62728", "VW-Dyn Corr120 (d=1)"),
        ("Corr120_d16", "NB-VW", "--s", "#FF7F0E", "VW-Dyn Corr120 (d=16)"),
        ("Corr120_d1", "FB", ":v", "#8C564B", "Static-Bal Corr120"),
        ("Ultra80_d1", "NB-VW", "-^", "#2CA02C", "VW-Dyn Ultra80 (d=1)"),
        ("Hetero120_d1", "NB-VW", "-D", "#1F77B4", "VW-Dyn Hetero120 (d=1)"),
    ]
    for s, m, fmt, col, lbl in sc_styles:
        ys = [med(by_sc[(s, p, m)]) for p in ps]
        ax2.plot(ps, ys, fmt, color=col, lw=1.35, ms=4.2, label=lbl)
    ax2.set_xticks(ps)
    ax2.set_xlabel("Physical Cores P (Single NUMA Node 0)")
    ax2.set_ylabel("Speedup T(1) / T(P)")
    ax2.set_title("(b) Multi-Core Strong Scaling (Low & High Churn)")
    ax2.set_ylim(0, 34)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=6.6, frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_dyn_scaling.pdf"), bbox_inches="tight")
    plt.close(fig)

def make_fig4():
    e2e = read_csv("e2e_cloud.csv")
    by_e2e = defaultdict(list)
    for r in e2e:
        by_e2e[(r["series"], r["order"], r["mode"])].append(float(r["over_vw"]))

    mem = read_csv("memory_cloud.csv")
    by_mem = defaultdict(list)
    for r in mem:
        if r["suite"] == "A-Mem":
            by_mem[(r["series"], r["mode"])].append((float(r["P"])/(1024**2), float(r["VmHWM"])/(1024**2)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45))
    pai_s = ["PAI-5min", "PAI-1min", "PAI-event5", "PAI-large"]
    pai_lbl = ["PAI-5m", "PAI-1m", "PAI-ev5", "PAI-lg"]
    x = np.arange(len(pai_s))
    w = 0.20
    ord_styles = [
        ("local", "#1F77B4", "Local"),
        ("monotone", "#2CA02C", "Monotone"),
        ("zipf", "#FF7F0E", "Zipf"),
        ("repeat", "#D62728", "Repeat"),
    ]
    for idx, (o, col, lbl) in enumerate(ord_styles):
        ys = [med(by_e2e[(s, o, "Memoized Warm Dual")]) for s in pai_s]
        ax1.bar(x + (idx - 1.5)*w, ys, w, color=col, edgecolor="black", lw=0.4, label=lbl)
    ax1.axhline(1.0, color="#2C3E50", ls="--", lw=0.9)
    ax1.set_yscale("log")
    ax1.set_ylim(0.08, 25)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pai_lbl)
    ax1.set_ylabel("Service Ratio (Memo-Dual / VW-Dyn)")
    ax1.set_title("(a) PAI End-to-End (>1: VW-Dyn Faster)")
    ax1.grid(axis="y")
    ax1.legend(ncol=2, loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)

    ms_list = ["Corr120_d1", "Corr160_d1", "Hetero120_d1", "Ultra80_d1"]
    ms_lbl = ["Corr120", "Corr160", "Hetero120", "Ultra80"]
    xm = np.arange(len(ms_list))
    wm = 0.26
    p_fs = [med([z[0] for z in by_mem[(s, "FS")]]) for s in ms_list]
    p_co = [med([z[0] for z in by_mem[(s, "NB-Coupled")]]) for s in ms_list]
    p_vw = [med([z[0] for z in by_mem[(s, "NB-VW")]]) for s in ms_list]
    h_fs = [med([z[1] for z in by_mem[(s, "FS")]]) for s in ms_list]
    h_co = [med([z[1] for z in by_mem[(s, "NB-Coupled")]]) for s in ms_list]
    h_vw = [med([z[1] for z in by_mem[(s, "NB-VW")]]) for s in ms_list]

    ax2.bar(xm - wm, h_fs, wm, color="#D5DBDB", edgecolor="#566573", hatch="///", lw=0.5, label="VmHWM (Static-Spine)")
    ax2.bar(xm, h_co, wm, color="#FADBD8", edgecolor="#922B21", hatch="///", lw=0.5, label="VmHWM (Coupled-Dyn)")
    ax2.bar(xm + wm, h_vw, wm, color="#D4E6F1", edgecolor="#1F618D", hatch="///", lw=0.5, label="VmHWM (VW-Dyn)")
    ax2.bar(xm - wm, p_fs, wm, color="#566573", edgecolor="black", lw=0.4, label="Logical P (Static-Spine)")
    ax2.bar(xm, p_co, wm, color="#C0392B", edgecolor="black", lw=0.4, label="Logical P (Coupled-Dyn)")
    ax2.bar(xm + wm, p_vw, wm, color="#1F77B4", edgecolor="black", lw=0.4, label="Logical P (VW-Dyn)")
    ax2.set_yscale("log")
    ax2.set_ylim(1, 2800)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(ms_lbl)
    ax2.set_ylabel("Memory (MiB, Log Scale)")
    ax2.set_title("(b) Persistent Logical P vs. Process VmHWM")
    ax2.grid(axis="y")
    ax2.legend(ncol=2, loc="upper right", fontsize=5.9, frameon=True, framealpha=0.92)

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig_pai_e2e_mem.pdf"), bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 vector PDF figures successfully.")
