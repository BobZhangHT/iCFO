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
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
DPI = 300
PCS, OVER, RISK = [
    f"{s} (%)" for s in ("PCS", "Over_Allo", "Risk_Over50")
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


def fill(style):
    return {
        "facecolor": style.color,
        "edgecolor": INK,
        "lw": 0.6,
        "hatch": style.hatch,
        "zorder": style.zorder,
    }


def method_handle(s):
    return Line2D([], [], label=s.label, marker=s.marker, color=s.color,
                  mec=INK, ms=6.5, lw=1.8)


def method_rows(ax, labels=True, compact=False):
    names = [I if m == I else s.label for m, s in METHODS.items()]
    if compact:
        names = [name.replace(" (", "\n(") for name in names]
    ax.set_yticks(range(len(names)), names if labels else [], fontsize=8.5)
    if labels:
        ax.get_yticklabels()[0].set(weight="bold", color=NAVY)
    ax.grid(False, axis="y")


def pcs_label(ax, x, y, value, offset, method):
    ax.annotate(f"{value:.1f}", (x, y), (offset, 0), textcoords="offset points",
                ha="left" if offset > 0 else "right", va="center", fontsize=8.5,
                color=NAVY if method == I else INK,
                weight="bold" if method == I else "normal")


def legend(fig):
    fig.legend(
        handles=[method_handle(s) for s in METHODS.values()],
        loc="lower center",
        bbox_to_anchor=(0.5, 4 / (fig.get_figheight() * 72)),
        frameon=False,
        ncols=5,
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

    ax = panel(fig, 62, 74, 183, 117, "C  PCS range across S1–S12 (%) ↑")
    ax.set(xlim=(0, 104), xticks=[20, 40, 60, 80], ylim=(4.65, -0.85),
           xlabel="PCS across S1–S12 (%) ↑")
    method_rows(ax, compact=True)
    for j, (m, s) in enumerate(METHODS.items()):
        values = [d["methods"][m][PCS]["mean"] for d in f["fixed"].values()]
        low, high = min(values), max(values)
        mean = overall["methods"][m][PCS]["mean"]
        ax.plot([low, high], [j, j], color=s.color, lw=2.8 if m == I else 1.8, zorder=4)
        ax.plot(low, j, "o", mfc="white", mec=s.color, mew=1.4, ms=5.8, zorder=8)
        ax.plot(mean, j, s.marker, color=s.color, mec=INK, mew=0.65,
                ms=7.8 if m == I else 5.8, zorder=s.zorder)
        ax.plot(high, j, "|", color=s.color, mew=1.8, ms=8, zorder=8)
        pcs_label(ax, low, j, low, -5, m)
        pcs_label(ax, high, j, high, 5, m)
    symbols = [
        Line2D([], [], color="#444444", ls="none", marker=marker, label=label,
               mfc="white" if label == "Min" else "#444444", mew=1.4)
        for marker, label in [("o", "Min"), ("o", "Mean"), ("|", "Max")]
    ]
    ax.legend(handles=symbols, loc="upper center", ncols=3, fontsize=8.5,
              frameon=False, borderaxespad=0, borderpad=0.15, handlelength=1)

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
    fig.legend(handles=curves, loc="center", bbox_to_anchor=(402.5 / 518.4, 32 / (72*5.6)),
               ncols=2, frameon=False, borderpad=0, handlelength=2, columnspacing=1.4)
    legend(fig)
    return fig


def random_curves(f):
    fig = page(3.05)
    rows = [f["random"][k] for k in ("concordant", "upward_shift", "downward_shift")]
    for x, q, title, limits, ticks in [
        (38, PCS, "A  Random-curve PCS (%) ↑", (18, 69), range(20, 61, 10)),
        (210, OVER, "B  Overdose allocation (%) ↓", (0, 34), range(0, 31, 5)),
    ]:
        ax = panel(fig, x, 52, 128, 141, title)
        ax.set(xlim=(-0.48, 2.48), ylim=limits, yticks=ticks)
        ax.set_xticks(range(3), ["Concord.", "Up\nshift", "Down\nshift"])
        ax.grid(False, axis="x")
        for idx, row in enumerate(rows):
            methods = row["methods"]
            ax.hlines(methods[I][q]["mean"], idx - 0.34, idx + 0.34,
                      color=METHODS[I].color, ls="--", lw=0.85, alpha=0.55, zorder=2)
            for j, (m, s) in enumerate(METHODS.items()):
                v = methods[m][q]
                ax.errorbar(idx + (j - 2) * 0.135, v["mean"], yerr=1.96 * v["mcse"],
                            fmt=s.marker, color=s.color, mec=INK, mew=0.6,
                            ms=6.8 if m == I else 5, ecolor=s.color, elinewidth=1.1,
                            capsize=1.8, capthick=0.9, barsabove=True, zorder=s.zorder)
    ax = panel(fig, 381, 52, 130, 141, "C   Efficiency vs. safety", "Concordant PCS (%) ↑")
    ax.set(
        xlim=(17.8, 33.5),
        ylim=(49.5, 63),
        xticks=[18, 21, 24, 27, 30],
        yticks=[50, 53, 56, 59, 62],
    )
    ax.set_xlabel("Upward-shift overdose allocation (%) ↓", fontsize=8, x=0.42)
    ax.text(0.04, 0.96, "Better ↖", transform=ax.transAxes, va="top", color=NAVY)
    offsets = {I: (46, 2), C: (0, -19), B: (15, 12), P: (-19, 18), R: (0, -27)}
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
    legend(fig)
    return fig


def mechanism(f):
    fig = page(5.8)
    ax = panel(fig, 82, 251, 194, 141, "A  Component ablations (Δ vs. Full iCFO)")
    variants = [
        ("iCFO-Local", "No global layer"),
        ("iCFO-Global", "No local layer"),
        ("iCFO-NoCoh", "No coherence\nguard"),
        ("iCFO-BorrowOnlySafety", "Borrow-only\nscreen"),
        ("iCFO-CurrPAVA", "Current-only\nPAVA"),
    ]
    ax.set(xlim=(-25, 11), xticks=[-20, -10, 0, 10], ylim=(4.6, -0.6),
           xlabel="Change vs. Full iCFO (pp; < 0 = worse)")
    ax.set_yticks(range(len(variants)), [label for _, label in variants])
    ax.grid(False, axis="y")
    for boundary in (0.5, 1.5, 2.5, 3.5):
        ax.axhline(boundary, color="#e0e0e0", lw=0.6)
    ax.axvline(0, color="#444444", ls="--", lw=0.95, zorder=2)
    regimes, scenarios = f["ablation_regimes"], f["ablation"]
    metrics = [
        (regimes["Concordant"], PCS, "Concordant PCS", "#0072B2", "o"),
        (regimes["Upward Shift"], RISK, "Upward safety (−ΔRisk)", "#D55E00", "s"),
        (scenarios["S10"], PCS, "S10 PCS", "#009E73", "^"),
        (scenarios["S11"], PCS, "S11 PCS", "#CC79A7", "D"),
    ]
    handles = []
    for dy, (group, q, label, color, marker) in zip((-0.27, -0.09, 0.09, 0.27), metrics):
        methods = group["methods"]
        full = methods[I][q]["mean"]
        style = dict(marker=marker, color=color, ms=4.8, mec=INK, mew=0.5)
        handles.append(Line2D([], [], label=label, lw=1.35, **style))
        for row, (m, _) in enumerate(variants):
            value = methods[m][q]["mean"]
            delta = full - value if q == RISK else value - full
            y = row + dy
            ax.plot([0, delta], [y, y], lw=1.35, color=color, alpha=0.85, zorder=4)
            ax.plot(delta, y, zorder=8, **style)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.345, 199/(72*5.8)),
               ncols=2, frameon=False, handlelength=1.5, columnspacing=1.2)
    ax = panel(fig, 344, 251, 165, 141, "B  Hyperparameter sensitivity")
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
    fig.legend(markers, ["Overall PCS ↑", "Upward Risk ≥ 50% ↓"], frameon=False,
               loc="center", bbox_to_anchor=(0.823, 199/(72*5.8)), handlelength=1)

    ax = panel(fig, 39, 57, 218, 105, r"C  Sample size & target $\phi = 0.20$", "Mean PCS (%) ↑")
    ax.set(xlim=(-0.48, 3.48), ylim=(46, 65), yticks=[50, 55, 60, 65])
    ax.grid(False, axis="x")
    ax.axvline(2.5, color="#bbbbbb", ls="--", lw=0.75)
    groups = {
        f"N={n}": [f["sample_size"][f"{k} N={n}"] for k in ("S1", "S5", "S6", "S9")]
        for n in (18, 24, 30)
    }
    groups[r"$\phi=0.20$"] = [f["target_rate"][k] for k in ("P1", "P2", "P3", "P4")]
    ax.set_xticks(range(len(groups)), list(groups))
    for col, group in enumerate(groups.values()):
        for j, (m, s) in enumerate(METHODS.items()):
            values = [row["methods"][m][PCS] for row in group]
            mean = np.mean([v["mean"] for v in values])
            mcse = np.sqrt(sum(v["mcse"] ** 2 for v in values)) / len(values)
            if m == I:
                ax.hlines(mean, col - 0.34, col + 0.34, color=s.color,
                          ls="--", lw=0.85, alpha=0.55, zorder=2)
            ax.errorbar(col + (j - 2) * 0.135, mean, yerr=1.96 * mcse,
                        fmt=s.marker, color=s.color, mec=INK, mew=0.6,
                        ms=6.5 if m == I else 4.8, ecolor=s.color, elinewidth=1.1,
                        capsize=1.8, capthick=0.9, barsabove=True, zorder=s.zorder)

    ax = panel(fig, 344, 57, 165, 105, "D  Mean time per decision ↓")
    quad, mcmc = "rMAP-BLRM (2D quad)", "rMAP-BLRM (MCMC)"
    rows = [
        (B, B, B, 3),
        (C, C, C, 3),
        (I, "iCFO warm", "iCFO", 3),
        (R, quad, "rMAP (2D quad)", 3),
        (R, mcmc, "rMAP (MCMC)", 2),
    ]
    timing = f["timing"]
    means = {key: timing[key]["c"]["mean_ms"] for _, key, _, _ in rows}
    ax.set_xscale("log")
    ax.set(
        xlim=(0.01, 35),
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
    legend(fig)
    return fig


def real(r):
    fig = page(5.35)
    trajectories = {}
    for j, key in enumerate(["eribulin", "edotecarin"]):
        trial = r["trials"][key]
        rows = trial["replay"][I]["cohorts"]
        x = np.arange(1, len(rows) + 1)
        ax = panel(
            fig,
            44 + 257 * j,
            245,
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
                trajectories[m] = line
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
            ax.text(-0.025, -0.19, "iCFO DLTs", transform=ax.transAxes,
                    ha="right", va="center", color=NAVY, fontsize=8)
            ax.text(0.7, 16.2, "C2: iBOIN escalates", color="#923f00")
            ax.annotate("", xy=(2.5, 12), xytext=(2.25, 16.1),
                        arrowprops=dict(arrowstyle="->", color="#923f00",
                                        lw=1, connectionstyle="arc3,rad=0.2"))
        n = 3 * trial["scenario"]["ncohort"]
        ax = panel(fig, 88 + 224 * j, 64, 182, 116,
                   f"{'CD'[j]}  {key.title()} redesign (N = {n}): PCS (%) ↑")
        ax.title.set(fontsize=9, x=0.48 if j else 0.41)
        ax.set(xlim=(57, 76.5) if j else (66.5, 83), ylim=(4.6, -0.6),
               xticks=[60, 65, 70, 75] if j else [68, 72, 76, 80], xlabel="PCS (%) ↑")
        method_rows(ax, labels=not j)
        methods = trial["prospective"]["methods"]
        ax.axvline(methods[I][PCS]["mean"], color=METHODS[I].color, ls="--",
                   lw=0.9, alpha=0.65, zorder=2)
        for row, (m, s) in enumerate(METHODS.items()):
            v = methods[m][PCS]
            mean, err = v["mean"], 1.96 * v["mcse"]
            ax.errorbar(mean, row, xerr=err, fmt=s.marker, color=s.color,
                        mec=INK, mew=0.6, ms=7.5 if m == I else 5.5,
                        ecolor=s.color, elinewidth=1.2, capsize=2.2,
                        barsabove=True, zorder=s.zorder)
            pcs_label(ax, mean + err, row, mean, 4, m)
    symbols = [trajectories[m] if m in trajectories else method_handle(s)
               for m, s in METHODS.items()]
    fig.legend(
        handles=symbols + [g, local],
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
