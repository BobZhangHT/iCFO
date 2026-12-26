"""Rebuild the four main figures from the archived simulation summaries."""

import json
import warnings
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
DPI = 300
PCS, OVER, RISK, MTD = [
    f"{s} (%)" for s in ("PCS", "Over_Allo", "Risk_Over50", "MTD_Allo")
]
I, C, B, P, R = "iCFO", "CFO", "BOIN", "iBOIN(PESS=6)", "rMAP-BLRM"


class Style(NamedTuple):
    label: str
    color: str
    marker: str
    ls: object
    hatch: str
    lw: float
    zorder: int


METHODS = MappingProxyType(
    {
        I: Style("iCFO (Proposed)", "#0072B2", "o", "-", "", 2.2, 10),
        C: Style("CFO", "#009E73", "s", "--", "//", 1.6, 6),
        B: Style("BOIN", "#6E6E6E", "^", ":", "..", 1.5, 5),
        P: Style("iBOIN (PESS=6)", "#D55E00", "D", "-.", r"\\", 1.6, 7),
        R: Style("rMAP-BLRM", "#CC79A7", "v", (0, (4, 1.5, 1, 1.5)), "xx", 1.6, 8),
    }
)
ABL = {
    I: METHODS[I]._replace(label="Full iCFO"),
    "iCFO-Local": Style("No global layer", "#E69F00", "s", "--", "//", 1.6, 6),
    "iCFO-Global": Style("No local layer", "#009E73", "v", "-.", r"\\", 1.6, 6),
    "iCFO-NoCoh": Style("No coherence guard", "#56B4E9", "^", ":", "..", 1.5, 5),
    "iCFO-BorrowOnlySafety": Style("No safety guard", "#CC79A7", "o", "--", "++", 1.6, 6),
    "iCFO-CurrPAVA": Style("Current-only PAVA", "#F0E442", "D", "-.", "xx", 1.6, 7),
}
NAVY = "#172F50"
TEAL = "#008879"
INK = "#222222"
GLOBAL = r"$\tilde{\omega}_G$"
LOCAL = r"$\tilde{\omega}$"


def page(h):
    return plt.figure(figsize=(7.2, h), dpi=DPI)


def panel(fig, x, y, w, h, title, ylabel=""):
    W, H = fig.get_size_inches() * 72
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_title(title, pad=8)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    return ax


def note(fig, x, y, s, **kw):
    fig.text(
        x / 518.4, y / (72 * fig.get_figheight()), s, ha="center", va="center", **kw
    )


def fill(style):
    return {
        "facecolor": style.color,
        "edgecolor": INK,
        "lw": 0.6,
        "hatch": style.hatch,
        "zorder": style.zorder,
    }


def legend(fig, styles=METHODS, x=0.5, y=3, cols=5, extra=()):
    handles = [Patch(label=s.label, **fill(s)) for s in styles.values()]
    fig.legend(
        handles=handles + list(extra),
        loc="lower center",
        bbox_to_anchor=(x, y / (fig.get_figheight() * 72)),
        frameon=False,
        ncols=cols,
        columnspacing=1.35,
        handlelength=1.65,
        handletextpad=0.5,
        borderaxespad=0,
    )


def mark(ax, x, y, s, dx=0, dy=4, **kw):
    ax.annotate(
        s,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="center",
        va="bottom" if dy >= 0 else "top",
        zorder=20,
        **kw,
    )


def decimal(v):
    return str(
        Decimal(str(round(v, 8))).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
    )


def bars(ax, groups, labels, styles=METHODS):
    """Each group supplies its own endpoint and method summary."""
    step = 0.85 / len(styles)
    peak = 0
    for j, m in enumerate(styles):
        rows = [d["methods"][m][q] for d, q in groups]
        vals = np.array([v["mean"] for v in rows])
        err = np.array([1.96 * v["mcse"] for v in rows])
        pos = np.arange(len(rows)) + (j - (len(styles) - 1) / 2) * step
        ax.bar(pos, vals, width=0.91 * step, **fill(styles[m]))
        ax.errorbar(pos, vals, yerr=err, fmt="none", capsize=1.3,
                    capthick=0.7, lw=0.75, color="#111111", zorder=12)
        peak = max(peak, max(vals + err))
    ax.set(xlim=(-0.69, len(groups) - 0.47), ylim=(0, 1.10 * peak))
    ax.set_xticks(range(len(groups)), labels)
    ax.grid(False, axis="x")


def weights(ax, x, y, global_weight=True, label=None):
    return ax.plot(
        x,
        y,
        "o-" if global_weight else "s--",
        color=NAVY if global_weight else TEAL,
        ms=4,
        mfc=NAVY if global_weight else "white",
        lw=1.7,
        label=label,
    )[0]


@mpl.rc_context({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10.5})
def fixed(f):
    fig = page(5.6)
    concordant, upward, overall = (f["regimes"][k] for k in
                                   ("Concordant", "Upward Shift", "Overall"))
    ax = panel(fig, 37, 246, 199, 131, "A  Efficiency–safety frontier (S1–S12)",
               "Concordant PCS (%) ↑")
    ax.set(xlim=(38, 61), ylim=(47, 79), xticks=range(40, 61, 5),
           yticks=range(50, 80, 5), xlabel="Upward-shift overdose allocation (%) ↓")
    ax.annotate("Better", (38.6, 78), (40, 73), color="#555555",
                arrowprops=dict(arrowstyle="->", ls="--", color="#555555"))
    offsets = {I: (7, -3), C: (-12, -12), B: (8, 8), P: (-77, 11), R: (7, 3)}
    for key, style in METHODS.items():
        x = upward["methods"][key][OVER]
        y = concordant["methods"][key][PCS]
        point = (x["mean"], y["mean"])
        ax.errorbar(*point, xerr=1.96*x["mcse"], yerr=1.96*y["mcse"],
                    fmt=style.marker, color=style.color, mec=INK, mew=0.65,
                    ms=8 if key == I else 5, capsize=1.4, ecolor=INK,
                    elinewidth=0.75, barsabove=True, zorder=style.zorder)
        ax.annotate(style.label, point, offsets[key], textcoords="offset points",
                    va="center", color=NAVY if key == I else INK,
                    weight="bold" if key == I else "normal")

    ax = panel(fig, 343, 246, 168, 131, "B  Paired advantage of iCFO (±1.96 MCSE)")
    ax.title.set_x(0.25)
    ax.set(xlim=(-12.5, 25.5), ylim=(-0.5, 4.05), xticks=[-10, 0, 10, 20],
           xlabel="Paired advantage (pp; > 0 favors iCFO)")
    ax.xaxis.label.set_x(0.40)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(False)
    ax.axvline(0, ymax=0.88, color="#555555", ls="--", lw=0.9)
    rows = [
        (concordant, PCS, 1, "Concordant\nPCS gain"),
        (overall, PCS, 1, "Overall\nPCS gain"),
        (upward, OVER, -1, "Upward overdose\nreduction"),
        (upward, RISK, -1, "Upward Risk ≥ 50%\nreduction"),
    ]
    ax.set_yticks([3, 2, 1, 0], [label for _, _, _, label in rows])
    for key, shift in [(C, 0.21), (P, -0.21)]:
        style = METHODS[key]
        for j, (group, metric, direction, _) in enumerate(rows):
            v = group["contrasts"][f"iCFO - {key}"][metric]
            value, err = direction * v["mean"], 1.96 * v["mcse"]
            y = 3-j+shift
            ax.barh(y, value, height=0.31, label=None if j else "vs. "+style.label,
                    **fill(style))
            ax.errorbar(value, y, xerr=err, fmt="none", color=INK,
                        capsize=2, lw=1, zorder=12)
            sign = 1 if value >= 0 else -1
            ax.annotate(("+" if sign > 0 else "−")+decimal(abs(value)),
                        (value+sign*err, y), (3*sign, 0), textcoords="offset points",
                        va="center", ha="left" if sign > 0 else "right")
    ax.legend(loc="upper center", ncols=2, columnspacing=1, handlelength=1.2,
              handletextpad=0.4, frameon=False, borderaxespad=0, fontsize=9.5)

    ax = panel(fig, 37, 74, 208, 117, "C  Efficiency vs. worst-case PCS (S1–S12)",
               "Concordant PCS (%) ↑")
    ax.set(xlim=(12, 57), ylim=(47, 79), xticks=[15, 25, 35, 45, 55],
           yticks=range(50, 80, 5), xlabel="Worst-case PCS across S1–S12 (%) ↑")
    ax.annotate("Better", (55.5, 78), (49.5, 73), ha="right", color="#555555",
                arrowprops=dict(arrowstyle="->", ls="--", color="#555555"))
    offsets = {
        I: (-11, -2, "right"),
        C: (-11, -6, "right"),
        B: (0, -11, "center"),
        P: (-10, 6, "right"),
        R: (10, 0, "left"),
    }
    for key, style in METHODS.items():
        x = min((f["fixed"][f"S{i}"]["methods"][key][PCS] for i in range(1, 13)),
                key=lambda v: v["mean"])
        y = concordant["methods"][key][PCS]
        point = (x["mean"], y["mean"])
        ax.errorbar(*point, xerr=1.96*x["mcse"], yerr=1.96*y["mcse"],
                    fmt=style.marker, color=style.color, mec=INK, mew=0.65,
                    ms=8 if key == I else 5, capsize=1.4, ecolor=INK,
                    elinewidth=0.75, barsabove=True, zorder=style.zorder)
        dx, dy, ha = offsets[key]
        ax.annotate(style.label, point, (dx, dy), textcoords="offset points",
                    ha=ha, va="center", color=NAVY if key == I else INK,
                    weight="bold" if key == I else "normal")

    ax = panel(fig, 292, 74, 221, 117, "D  Dynamic borrowing across S1–S12", "Borrowing weight")
    for j, l in enumerate(["Concordant", "Upward shift", "Downward/local"]):
        ax.axvspan(
            -0.5 + 4 * j, 3.5 + 4 * j, color=["#e9f2f9", "#fcf0df", "#e8f4ee"][j], lw=0
        )
        ax.text(1.5 + 4 * j, 0.96, l.replace("/", "/\n"), ha="center", va="center")
    for boundary in (3.5, 7.5):
        ax.axvline(boundary, color="#555555", ls="--", lw=0.75)
    x = np.arange(12)
    curves = []
    for key, flag, label in [("Mean_Omega_G", True, "Global " + GLOBAL),
                             ("Mean_Omega", False, "Marginal " + LOCAL)]:
        values = [f["fixed"][f"S{i+1}"]["methods"][I][key]["mean"] for i in x]
        curves.append(weights(ax, x, values, flag, label))
    ax.set(xlim=(-0.5, 11.5), ylim=(0, 1.08), yticks=np.arange(0, 0.9, 0.2))
    ax.set_xticks(x, [f"S{i+1}" for i in x], rotation=90)
    note(fig, 140, 30, "A–C   Whiskers show ±1.96 MCSE.")
    fig.legend(handles=curves, loc="center", bbox_to_anchor=(0.75, 30 / (72*5.6)),
               ncols=2, frameon=False, borderpad=0, handlelength=2, columnspacing=1.4)
    legend(fig)
    return fig


def random_curves(f):
    fig = page(3.2)
    rows = [f["random"][k] for k in ("concordant", "upward_shift", "downward_shift")]
    for x, q, title, yl in [
        (38, PCS, "A   Random-curve PCS", "PCS (%) ↑"),
        (210, OVER, "B   Overdose allocation", "Allocation (%) ↓"),
    ]:
        ax = panel(fig, x, 74, 128, 129, title, yl)
        bars(
            ax,
            [(d, q) for d in rows],
            ["Concord.", "Up\nshift", "Down\nshift"],
        )
    ax = panel(fig, 381, 74, 130, 129, "C   Efficiency vs. safety", "Concordant PCS (%) ↑")
    ax.set(
        xlim=(17.8, 33.5),
        ylim=(50, 63),
        xticks=[18, 21, 24, 27, 30],
        yticks=[50, 53, 56, 59, 62],
    )
    ax.set_xlabel("Upward-shift overdose allocation (%) ↓", fontsize=8, x=0.42)
    ax.text(0.04, 0.96, "Better ↖", transform=ax.transAxes, va="top", color=NAVY)
    offsets = {I: (46, 2), C: (0, -19), B: (15, 12), P: (-19, 18), R: (0, -23)}
    for m, s in METHODS.items():
        overdose = f["random"]["upward_shift"]["methods"][m][OVER]
        pcs = f["random"]["concordant"]["methods"][m][PCS]
        x, y = overdose["mean"], pcs["mean"]
        ax.errorbar(
            x, y,
            xerr=1.96 * overdose["mcse"],
            yerr=1.96 * pcs["mcse"],
            fmt="none", ecolor=s.color, lw=0.9, alpha=0.65, zorder=3,
        )
        ax.plot(
            x,
            y,
            marker=s.marker,
            color=s.color,
            ms=6,
            mec=INK,
            mew=0.55,
            zorder=s.zorder,
        )
        mark(ax, x, y, s.label, *offsets[m], weight="bold" if m == I else "normal",
             color=NAVY if m == I else INK)
    cfg = f["settings"]
    note(
        fig,
        259,
        34,
        f"{cfg['random_curves']:,} curves × {cfg['random_trials_per_curve']} trials per regime     A–C   ±1.96 cluster MCSE     C   Concordant PCS vs. upward-shift overdosing",
    )
    legend(fig)
    return fig


def mechanism(f):
    fig = page(5.7)
    ax = panel(fig, 39, 250, 255, 133, "A   Component ablations", "Percent")
    d = f["ablation_regimes"]
    groups = [(d["Concordant"], PCS), (d["Upward Shift"], RISK), (d["Overall"], PCS)]
    bars(ax, groups, ["Concordant\nPCS ↑", "Upward\nrisk ≥50% ↓", "Overall\nPCS ↑"],
         styles=ABL)
    ax.set_yticks(range(0, 81, 20))
    handles = [Patch(label=s.label, **fill(s)) for s in ABL.values()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.32, 196/(72*5.7)),
               ncols=2, frameon=False, handlelength=1.5, columnspacing=1.2)
    ax = panel(fig, 364, 250, 142, 133, "B   Sensitivity")
    d = f["sensitivity_regimes"]
    keys = [I, "M_max=3", "M_max=9", "pi_g=0.3", "pi_g=0.7", "pi_l=0.5"]
    markers = []
    for k, q, fmt, color in [
        ("Overall", PCS, "o", NAVY),
        ("Upward Shift", RISK, "s", TEAL),
    ]:
        vals = [d[k]["methods"][m][q] for m in keys]
        points = ax.errorbar(
            [v["mean"] for v in vals],
            range(6),
            xerr=[1.96 * v["mcse"] for v in vals],
            fmt=fmt,
            ms=4,
            color=color,
            capsize=2,
            lw=1.2,
        )
        markers.append(points.lines[0])
    ax.set(xlim=(39, 65), xticks=[40, 50, 60], ylim=(5.5, -0.5), xlabel="Percent")
    ax.set_yticks(
        range(6),
        [
            "Default",
            r"$M_{\max}=3$",
            r"$M_{\max}=9$",
            r"$\pi_G=0.3$",
            r"$\pi_G=0.7$",
            r"$\pi_L=0.5$",
        ],
    )
    fig.legend(markers, ["Overall PCS ↑", "Upward risk ↓"], frameon=False,
               loc="center", bbox_to_anchor=(0.84, 206/(72*5.7)), handlelength=1)
    note(fig, 435, 182, "Default (6, 0.5, 0.8)")
    ax = panel(fig, 112, 62, 230, 94, "C   Time per decision ↓")
    quad, mcmc = "rMAP-BLRM (2D quad)", "rMAP-BLRM (MCMC)"
    rows = [
        (B, B, B, 3),
        (C, C, C, 3),
        (I, "iCFO warm", "iCFO", 3),
        (R, quad, quad, 3),
        (R, mcmc, mcmc, 2),
    ]
    timing = f["timing"]
    means = {key: timing[key]["c"]["mean_ms"] for _, key, _, _ in rows}
    ax.set_xscale("log")
    ax.set(
        xlim=(0.01, 30),
        ylim=(len(rows) - 0.5, -0.5),
        xlabel="Milliseconds (log scale) ↓",
    )
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.set_yticks(range(len(rows)), [row[2] for row in rows], ha="right")
    ax.grid(False, axis="y")
    ax.xaxis.set_minor_locator(NullLocator())
    for j, (m, key, label, digits) in enumerate(rows):
        v = means[key]
        ax.barh(j, v - 0.01, left=0.01, height=0.57, **fill(METHODS[m]))
        ax.annotate(
            f"{v:.{digits}f}",
            (v, j),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
        )
    cached = means["iCFO warm"]
    batch = f["batch_timing"]
    note(
        fig, 430, 127,
        f"Steady-state iCFO (C)\n{means[quad] / cached:.1f}× faster than 2D quad\n"
        f"{means[mcmc] / cached:.0f}× faster than MCMC",
    )
    note(fig, 430, 86, f"{batch[I]['trials']:,} S1 trials (C)\n"
         f"{batch[I]['c_ms']:.0f} ms (iCFO) vs. {batch[R]['c_ms']:.0f} ms (2D quad)")
    note(
        fig,
        259,
        15,
        "A–B   ±1.96 MCSE     Risk = trials with ≥50% overdosed     C   Compiled C steady-state mean (ms)\n"
        f"One-time universal CFO cutoff-table init: {timing['iCFO cold']['c']['mean_ms']:.1f} ms "
        "(shared by CFO and iCFO, once per φ)",
    )
    return fig


def real(r):
    fig = page(5.6)
    handles = []
    for j, key in enumerate(["eribulin", "edotecarin"]):
        trial = r["trials"][key]
        rows = trial["replay"][I]["cohorts"]
        x = np.arange(1, len(rows) + 1)
        ax = panel(
            fig,
            44 + 257 * j,
            263,
            177,
            112,
            ["A   Eribulin trajectory (partial overlap)", "B   Edotecarin trajectory (concordant)"][j],
            "Dose (mg/m²)",
        )
        ax.set(
            xlim=(0.55, len(rows) + 0.45),
            ylim=[(0.5, 2.34), (2.8, 17.1)][j],
            yticks=trial["scenario"]["doses"],
        )
        ax.set_xticks(x, [str(i) + ("*" if c["extended"] and not j else "")
                          for i, c in zip(x, rows)])
        ax.set_xlabel("Cohort", labelpad=14 if j else 1)
        twin = ax.twinx()
        twin.set(
            ylim=(0.4, 1.08) if j else (0, 0.76),
            yticks=np.arange(0.4, 1.01, 0.2) if j else np.arange(0, 0.71, 0.2),
            ylabel="Weight",
        )
        for m in [I, P] if j else [I]:
            s = METHODS[m]
            doses = [c["dose_mg_m2"] for c in trial["replay"][m]["cohorts"]]
            line = ax.plot(
                x,
                doses,
                drawstyle="steps-mid",
                color=s.color,
                lw=s.lw,
                ls=s.ls,
                marker=s.marker,
                ms=5 if m == I else 8,
                mfc=s.color if m == I else "white",
                zorder=s.zorder,
                label=s.label,
            )[0]
            if j:
                handles.append(line)
        g = weights(twin, x, [c["omega_g"] for c in rows], True, "Global " + GLOBAL)
        g.set_linestyle(":")
        if not j:
            local = weights(
                twin,
                x,
                [c["omega"][3] for c in rows],
                False,
                r"Dose 4 $\tilde{\omega}_4$",
            )
            for i, c, dy in zip(x, rows, [5, 5, -8, 5, 6, 6]):
                mark(
                    ax,
                    i,
                    c["dose_mg_m2"],
                    f"{c['dlt']}/3" + (" [Elim.]" if i == 4 else ""),
                    {3: -1, 5: 2}.get(i, 0),
                    dy,
                )
        else:
            for i, c in zip(x, rows):
                ax.text(i, -0.19, f"{c['dlt']}/3" + ("*" if c["extended"] else ""),
                        transform=ax.get_xaxis_transform(), ha="center", va="center",
                        color=NAVY, fontsize=8)
            ax.text(-0.025, -0.19, "DLTs", transform=ax.transAxes,
                    ha="right", va="center", color=NAVY, fontsize=8)
            ax.text(0.7, 16.2, "C2: iBOIN escalates", color="#923f00")
            ax.annotate("", xy=(2.5, 12), xytext=(2.25, 16.1),
                        arrowprops=dict(arrowstyle="->", color="#923f00",
                                        lw=1, connectionstyle="arc3,rad=0.2"))
        n = 3 * trial["scenario"]["ncohort"]
        ax = panel(
            fig,
            44 + 257 * j,
            81,
            205,
            113,
            f"{'CD'[j]}   {key.title()} redesign (N = {n})",
            "Percent",
        )
        bars(
            ax,
            [(trial["prospective"], q) for q in (PCS, MTD if j else OVER)],
            ["PCS ↑", "MTD allocation ↑" if j else "Overdose allocation ↓"],
        )
    note(
        fig,
        259,
        48,
        f"A–B   * Extension cohort (replicated rate)     C–D   {r['reps']:,} trials per design, ±1.96 MCSE",
    )
    # Pair each replay trajectory with its corresponding prospective bar.
    symbols = [Patch(**fill(s)) for s in METHODS.values()]
    for idx, line in zip([0, 3], handles):
        symbols[idx] = (symbols[idx], line)
    fig.legend(
        symbols + [g, local],
        [s.label for s in METHODS.values()] + [g.get_label(), local.get_label()],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.35)},
        handlelength=3.0,
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.002),
        frameon=False,
        borderaxespad=0,
    )
    return fig


def hits(path, box):
    # Test open segments separately. Closing a step path adds a spurious diagonal.
    return any(
        mpl.path.Path([a, b]).intersects_bbox(box, filled=False)
        for a, b in zip(path.vertices, path.vertices[1:])
    )


def audit(fig):
    """Check visible text, legend footprints and data ink in display pixels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    issues = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            box = t.get_window_extent(renderer)
            if box.width and box.height:
                boxes.append((t.get_text(), box))
    for (s, a), (t, b) in combinations(boxes, 2):
        if a.overlaps(b):
            issues.append(f"{s} / {t}")
    legends = [l.get_window_extent(renderer) for l in fig.legends]
    for a, b in combinations(legends, 2):
        if a.overlaps(b):
            issues.append("legends")
    for s, b in boxes + [("legend", a) for a in legends]:
        if not fig.bbox.contains(*b.min) or not fig.bbox.contains(*b.max):
            issues.append(f"{s} outside figure")
        for ax in fig.axes:
            if not b.overlaps(ax.bbox):
                continue
            if s == "legend":
                issues.append("legend inside panel")
            for bar in ax.patches:
                if bar.get_zorder() > 1 and bar.get_window_extent(renderer).overlaps(b):
                    issues.append(f"{s} / bar")
            for line in ax.lines:
                points = line.get_xydata()
                vertices = points
                if line.get_drawstyle() == "steps-mid":
                    mid = points[:-1, 0] + np.diff(points[:, 0]) / 2
                    vertices = np.column_stack(
                        (
                            np.r_[points[0, 0], mid.repeat(2), points[-1, 0]],
                            points[:, 1].repeat(2),
                        )
                    )
                p = line.get_transform().transform_path(mpl.path.Path(vertices))
                if line.get_linestyle() != "None" and hits(
                    p, b.padded(line.get_linewidth() * DPI / 144)
                ):
                    issues.append(f"{s} / curve")
                if line.get_marker() != "None":
                    pad = line.get_markersize() * DPI / 144
                    if any(
                        b.padded(pad).contains(*xy)
                        for xy in line.get_transform().transform(points)
                    ):
                        issues.append(f"{s} / marker")
            for coll in ax.collections:
                if any(
                    hits(p, b)
                    for p in map(coll.get_transform().transform_path, coll.get_paths())
                ):
                    issues.append(f"{s} / whisker")
    return {
        "text_boxes": len(boxes),
        "legend_boxes": len(legends),
        "collisions": len(issues),
        "issues": issues,
    }


def main():
    warnings.simplefilter("error")
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#555555",
            "text.color": INK,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "grid.color": "#808080",
            "hatch.linewidth": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "savefig.dpi": DPI,
        }
    )
    (OUT / "grayscale").mkdir(parents=True, exist_ok=True)
    f, r = [
        json.loads((ROOT / "results/tables" / file).read_text(encoding="utf8"))
        for file in ["full_sim_results.json", "real_trial_redesign.json"]
    ]
    manifest = {}
    for name, build, data in [
        ("fig1_fixed_oc", fixed, f),
        ("fig2_random_tradeoff", random_curves, f),
        ("fig3_mechanism_runtime", mechanism, f),
        ("fig4_real_bridging", real, r),
    ]:
        fig = build(data)
        check = audit(fig)
        print(name, "overlap check:", check)
        pdf, png, gray = (
            OUT / (name + ".pdf"),
            OUT / (name + ".png"),
            OUT / "grayscale" / (name + ".png"),
        )
        if name == "fig1_fixed_oc":
            gray = OUT / (name + "_gray.png")
        fig.savefig(pdf)
        fig.savefig(png)
        with Image.open(png) as im:
            im.convert("L").save(gray, dpi=(DPI, DPI))
            if name == "fig1_fixed_oc":
                (OUT / "grayscale" / png.name).write_bytes(gray.read_bytes())
            size = im.size
        manifest[name] = {
            "inches": list(fig.get_size_inches()),
            "pixels": size,
            "dpi": DPI,
            "files": [p.relative_to(ROOT).as_posix() for p in (pdf, png, gray)],
            "overlap_check": check,
        }
        plt.close(fig)
    (OUT / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )
    if any(v["overlap_check"]["collisions"] for v in manifest.values()):
        raise SystemExit("Layout check failed")


if __name__ == "__main__":
    main()
