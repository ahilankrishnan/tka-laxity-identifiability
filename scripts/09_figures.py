"""All manuscript figures (manuscript/figures), drawn at print size on the fixed panel grid.

Color system: anatomical hues (knee/plotstyle.py) identify ligament groups and loading modes; the three
calibration conditions (gaps only, full examination, true attachment sites) take light to dark slate shades (CAL),
and heat maps use a white-to-slate scale.
"""
import sys
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knee.plotstyle import (setup, letter, grid, shade, mix, HUE, COND_SHADE, WIDTH,  # noqa: E402
                            sequential_levels)
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.patches import Patch                                 # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402
from matplotlib.colors import Colormap, Normalize, ListedColormap, BoundaryNorm                    # noqa: E402
from matplotlib.image import AxesImage                               # noqa: E402
from knee.model import BUNDLES_REF as BUNDLES, GROUPS, T_REF         # noqa: E402
from knee.sampling import PARAM_NAMES                                # noqa: E402
from knee.subsets import SUBSETS                                     # noqa: E402
from knee.protocols import heldout_kinds                             # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "manuscript" / "figures"
GLAB = {"MCL": "MCL", "LCL": "LCL", "PCL": "PCL", "CAP": "capsule"}
PLAB = {"k_MCL": r"$k_\mathrm{MCL}$", "eps_MCL": r"$\varepsilon_{\mathrm{r},\mathrm{MCL}}$",
        "k_LCL": r"$k_\mathrm{LCL}$", "eps_LCL": r"$\varepsilon_{\mathrm{r},\mathrm{LCL}}$",
        "k_PCL": r"$k_\mathrm{PCL}$", "eps_PCL": r"$\varepsilon_{\mathrm{r},\mathrm{PCL}}$",
        "k_CAP": r"$k_\mathrm{CAP}$", "eps_CAP": r"$\varepsilon_{\mathrm{r},\mathrm{CAP}}$"}
SUB_SHADE = dict(zip(("Gaps", "Gaps+VV", "All"), COND_SHADE))
SUBLAB = {"All": "Full exam", "All 0": r"Full exam 0$^\circ$", "All 0/90": r"Full exam 0$^\circ$/90$^\circ$",
          "Gaps 0/90": r"Gaps 0$^\circ$/90$^\circ$"}   # display names of subsets


def save(fig: plt.Figure, name: str) -> None:
    """Write the figure as vector PDF."""
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 1
_BL = {"aMCL": "aMCL", "iMCL": "iMCL", "pMCL": "pMCL", "LCL": "LCL", "aPCL": "alPCL", "pPCL": "pmPCL",
       "mCAP": "pmCAP", "lCAP": "plCAP", "alCAP": "alCAP"}
# (title, horizontal axis, sign, depth axis, depth sign, end labels, labeled bundles)
# right knee, y medial: camera right vector = forward x up
MS_ATT = 3.8
_VIEWS = {"anterior": ("anterior view", 1, +1, 0, +1, ("lateral", "medial"), ("iMCL", "LCL", "alCAP")),
          "medial": ("medial view", 0, -1, 1, +1, ("anterior", "posterior"), ("aMCL", "pMCL", "mCAP")),
          "posterior": ("posterior view", 1, -1, 0, -1, ("medial", "lateral"), ("pPCL", "aPCL", "lCAP")),
          "lateral": ("lateral view", 0, +1, 1, -1, ("posterior", "anterior"), ("LCL", "alCAP", "lCAP"))}


def knee_view(ax: plt.Axes, parts: dict, view: str, fs: float = 9.0, origins: bool = False) -> None:
    """Orthographic, Lambert-shaded view of the knee mesh with ligament lines, attachments, and labeled bundles."""
    from matplotlib.collections import PolyCollection
    from knee.geometry3d import COLORS
    title, hax, hs, dax, ds, (left, right), labeled = _VIEWS[view]
    polys, cols, depth = [], [], []
    cam = np.zeros(3); cam[dax] = ds
    light = cam + np.array([0, 0, 0.6]); light /= np.linalg.norm(light)
    for n in ("insert", "femoral_component"):
        V, F = parts[n]
        T = V[F]
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        lam = 0.45 + 0.55 * np.abs(nrm @ light)
        base = np.array(COLORS[n])
        polys += list(np.stack([T[..., hax] * hs, T[..., 2]], -1))
        cols += list(np.clip(base[None] * lam[:, None], 0, 1))
        depth += list(T[..., dax].mean(1) * ds)
    o = np.argsort(depth)
    ax.add_collection(PolyCollection([polys[i] for i in o], facecolors=[cols[i] for i in o], edgecolors="none",
                                     antialiased=False, zorder=1))
    for n, (g, pf, pt) in BUNDLES.items():
        h = np.array([pf[hax], pt[hax]]) * hs
        v = np.array([pf[2], pt[2]])
        ax.plot(h, v, color=HUE[g], lw=1.1, zorder=3, solid_capstyle="round")
        ax.plot(h[0], v[0], "o", ms=MS_ATT, mfc="k", mec="k", mew=0.4, zorder=4)        # femoral: black
        ax.plot(h[1], v[1], "s", ms=MS_ATT * 0.9, mfc="white", mec="k", mew=0.7, zorder=4)  # distal: open square
    if origins:
        for (z0, lab, tx, ty) in ((0.0, r"$O_\mathrm{F}$", -28, -66), (T_REF[2], r"$O_\mathrm{T}$", -4, -66)):
            ax.plot(0, z0, marker="o", ms=3.8, mfc="white", mec="k", mew=0.7, zorder=6)
            ax.plot(0, z0, marker="+", ms=3.8, mec="k", mew=0.7, zorder=7)
            ax.annotate(lab, xy=(0, z0), xytext=(tx, ty), fontsize=fs, ha="center", va="top", zorder=7,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#606060", shrinkA=0, shrinkB=2.5))
    ax.set_xlim(-98, 98); ax.set_ylim(-100, 22); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=12, pad=2)
    # compact orientation indicator
    ax.annotate("", xy=(-9, -95), xytext=(9, -95),
                arrowprops=dict(arrowstyle="<|-|>,head_length=2.5,head_width=1.2", lw=0.5, color="#606060",
                                mutation_scale=1))
    ax.text(-12, -95, left, fontsize=8, ha="right", va="center", color="#606060")
    ax.text(12, -95, right, fontsize=8, ha="left", va="center", color="#606060")
    # axis triad at the lower left: in-plane axes as arrows, the viewing axis as a dot (toward) or cross (away)
    bx, by, L = -88.0, -97.0, 12.0
    tri = dict(arrowstyle="-|>,head_length=2.2,head_width=1.0", lw=0.6, color="#303030", mutation_scale=1,
               shrinkA=0, shrinkB=0)
    names = "xyz"
    # horizontal axis of the view points right for hs = +1 and left for hs = -1, so the triad starts on its tail side
    x0t = bx if hs > 0 else bx + L
    ax.annotate("", xy=(x0t + hs * L, by), xytext=(x0t, by), arrowprops=tri)
    ax.text(x0t + hs * (L + 4.5), by, f"${names[hax]}$", fontsize=8, ha="center", va="center")
    ax.annotate("", xy=(x0t, by + L), xytext=(x0t, by), arrowprops=tri)
    ax.text(x0t, by + L + 4, "$z$", fontsize=8, ha="center", va="center")
    ax.plot(x0t, by, marker="o", ms=4.2, mfc="white", mec="#303030", mew=0.6, zorder=6)
    ax.plot(x0t, by, marker="." if ds > 0 else "x", ms=2.6 if ds > 0 else 2.6, mec="#303030", mfc="#303030",
            mew=0.6, zorder=7)
    ax.text(x0t - hs * 6.0, by, f"${names[dax]}$", fontsize=8, ha="center", va="center")
    LW = 34.0
    items = sorted(((BUNDLES[n][2][hax] * hs, BUNDLES[n][2][2], n) for n in labeled), key=lambda q: q[1])
    used = {"L": [], "R": []}
    for hx, vz, n in items:
        side = "L" if hx < 0 else "R"
        ty = max(vz, -70.0) if side == "L" else vz      # keep left labels clear of the axis triad
        while any(abs(ty - u) < 12 for u in used[side]):
            ty += 12
        used[side].append(ty)
        # labels on each side end in one vertical line next to their leaders; LW fits the widest label
        tx = -97 + LW if side == "L" else 97 - LW
        ax.annotate(_BL[n], xy=(hx, vz), xytext=(tx, ty), fontsize=fs, color=HUE[BUNDLES[n][0]],
                    ha="right" if side == "L" else "left", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#808080", shrinkA=1.5, shrinkB=2))


def fig1() -> None:
    """Overview. (A) Ligament model in four views with ligament legend and the virtual laxity examination.
    (B) Workflow of the current study and the intended surgical use."""
    from knee.geometry3d import build
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch as FBP
    parts = build()
    FT, FL, FB = 12, 9, 9.5          # titles, labels, box text
    GRAY, EDGE = "#606060", "#4A4A4A"
    vw = 2.42; vh = vw * 122 / 168; gap = 0.36; hb = 2.30
    y0 = hb + 0.42
    H = y0 + 2 * vh + gap + 0.44
    W = WIDTH
    fig = plt.figure(figsize=(W, H))

    def head(x: float, y: float, letter_: str, title: str) -> None:
        """Bold panel letter and underlined panel title at (x, y) inches."""
        fig.text(x / W, y / H, r"\textbf{%s}" % letter_, fontsize=15, ha="left", va="baseline")
        fig.text((x + 0.24) / W, y / H, r"\underline{%s}" % title, fontsize=FT, ha="left", va="baseline")

    head(0.02, H - 0.22, "A", "ligament model")
    for k, v in enumerate(("anterior", "medial", "posterior", "lateral")):
        r_, c_ = divmod(k, 2)
        ax = fig.add_axes([(0.02 + c_ * (vw + 0.04)) / W, (y0 + (1 - r_) * (vh + gap)) / H, vw / W, vh / H])
        knee_view(ax, parts, v, fs=FL, origins=(v == "anterior"))
    # right column: ligament legend and loading conditions on one icon column and one text column
    xr = 2 * vw + 0.16
    hk = 2 * vh + gap
    axk = fig.add_axes([xr / W, y0 / H, (W - xr - 0.02) / W, hk / H])
    axk.set_xlim(0, 100); axk.set_ylim(0, 100); axk.axis("off")
    XI, XT = 18, 31   # icon center and text start, clear of the numbered circles at x = 3
    axk.text(0, 100, "ligaments", fontsize=FT, ha="left", va="top")
    axk.plot([0, 100], [95.3, 95.3], color="#B0B0B0", lw=0.5)
    ly = [90.3, 86.0, 81.7, 77.4, 73.1, 68.8]
    axk.plot(XI, ly[0], "o", ms=MS_ATT, mfc="k", mec="k", mew=0.4)
    axk.plot(XI, ly[1], "s", ms=MS_ATT * 0.9, mfc="white", mec="k", mew=0.7)
    for yy, g in zip(ly[2:], GROUPS):
        axk.plot([XI - 7, XI + 7], [yy, yy], color=HUE[g], lw=1.1)
    for yy, s_ in zip(ly, ["femoral site", "distal site"] + [GLAB[g] for g in GROUPS]):
        axk.text(XT, yy, s_, ha="left", va="center", fontsize=FL)
    axk.text(0, 62, "virtual laxity\nexamination", fontsize=FT, ha="left", va="top", linespacing=1.0)
    axk.plot([0, 100], [53.4, 53.4], color="#B0B0B0", lw=0.5)
    c = "#303030"
    hd = "head_length=2.6,head_width=1.3"
    two = dict(arrowstyle=f"<|-|>,{hd}", lw=0.8, color=c, mutation_scale=1, shrinkA=0, shrinkB=0)
    one = dict(arrowstyle=f"-|>,{hd}", lw=0.8, color=c, mutation_scale=1, shrinkA=0, shrinkB=0)
    rows = (44, 34, 24, 14)
    yc = rows[0]
    axk.plot([XI - 8, XI + 8], [yc, yc], color="#A0A0A0", lw=1.6, zorder=0)
    for xc in (XI - 4, XI + 4):
        axk.add_patch(FancyArrowPatch((xc, yc - 4), (xc, yc + 4), **two))
    yc = rows[1]; axk.add_patch(FancyArrowPatch((XI - 8, yc), (XI + 8, yc), **two))
    yc = rows[2]; axk.add_patch(FancyArrowPatch((XI - 8, yc - 1.8), (XI + 8, yc - 1.8), connectionstyle="arc3,rad=-0.55", **two))
    yc = rows[3]
    axk.plot([XI, XI], [yc - 5, yc + 5], color="#A0A0A0", lw=0.7, ls=(0, (2, 1.5)))
    t = np.radians(np.linspace(195, 345, 60)); ex, ey = XI + 8 * np.cos(t), yc + 2.8 * np.sin(t)
    axk.plot(ex[2:-2], ey[2:-2], color=c, lw=0.8)
    axk.add_patch(FancyArrowPatch((ex[3], ey[3]), (ex[0], ey[0]), **one))
    axk.add_patch(FancyArrowPatch((ex[-4], ey[-4]), (ex[-1], ey[-1]), **one))
    labels = ("gaps, 100 N\nper compartment", "AP, $\\pm$100 N", "VV, $\\pm$10 N m", "IE, $\\pm$3 N m")
    for k_, (yc, s_) in enumerate(zip(rows, labels)):
        axk.text(3, yc, str(k_ + 1), ha="center", va="center", fontsize=7.5,
                 bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="k", lw=0.5))
        axk.text(XT, yc, s_, ha="left", va="center", fontsize=FL, linespacing=1.1)
    # B: workflow; the current study (top) branches into the Fisher analysis and the calibration, and the
    # intended surgical use (bottom, dashed) is drawn separately
    head(0.02, hb + 0.14, "B", "study workflow and intended surgical use")
    wb, hb_ax = W - 0.04, hb - 0.12
    axb = fig.add_axes([0.02 / W, 0.03 / H, wb / W, hb_ax / H])
    axb.set_xlim(0, wb); axb.set_ylim(0, hb_ax); axb.axis("off")
    # flowchart style: tinted inputs, light gray process boxes, white outputs with a heavier frame, gray
    # arrows, and light filled group panels; every color comes from the manuscript palette
    INK, LINE = "#303030", "#606060"
    F_IN, F_PROC, F_PANEL = mix(HUE["slate"], "#FFFFFF", 0.80), "#F2F3F5", mix(HUE["slate"], "#FFFFFF", 0.96)
    arr = dict(arrowstyle="-|>,head_length=5.0,head_width=2.4", lw=0.9, color=LINE, shrinkA=0, shrinkB=0, mutation_scale=1)
    BH = 0.40

    def box(x0: float, x1: float, yc_: float, s_: str, fc: str = F_PROC, out: bool = False) -> None:
        """Rounded workflow box from x0 to x1 (in) centered at height yc_ (in); out marks an output box."""
        axb.add_patch(FBP((x0, yc_ - BH / 2), x1 - x0, BH, boxstyle="round,pad=0,rounding_size=0.06", fc=fc,
                          ec="#222222" if out else INK, lw=1.2 if out else 0.8, zorder=2))
        axb.text((x0 + x1) / 2, yc_, s_, ha="center", va="center", fontsize=FB, linespacing=1.05, color="#222222", zorder=3)

    def arrow(p0: tuple, p1: tuple) -> None:
        """Workflow arrow from p0 to p1 (in)."""
        axb.annotate("", xy=p1, xytext=p0, arrowprops=arr, zorder=1)

    def panel(y0_: float, h_: float, title: str, dashed: bool = False) -> None:
        """Light filled group panel with its title at the top left."""
        axb.add_patch(FBP((0.0, y0_), wb, h_, boxstyle="round,pad=0,rounding_size=0.08", fc=F_PANEL, ec="#B8B8B8",
                          lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=0))
        axb.text(0.10, y0_ + h_ - 0.06, r"\textbf{%s}" % title, fontsize=10.5, ha="left", va="top", color=INK)

    top = hb_ax - 0.02
    panel(top - 1.30, 1.30, "current study")
    y1, y2 = top - 0.42, top - 1.02
    P, E = (0.55, 2.35), (2.85, 4.65)
    F, C, Hh = (0.55, 2.35), (2.85, 4.65), (4.95, 6.30)
    box(*P, y1, "sampled ligament parameters", fc=F_IN)
    box(*E, y1, "virtual laxity examination\nwith measurement noise")
    arrow((P[1], y1), (E[0], y1))
    xe, yb_ = (E[0] + E[1]) / 2, y1 - BH / 2 - 0.065   # branch close below the examination box
    axb.plot([xe, xe], [y1 - BH / 2, yb_], color=LINE, lw=0.9, zorder=1)
    xf = (F[0] + F[1]) / 2
    axb.plot([xf, xe], [yb_, yb_], color=LINE, lw=0.9, zorder=1)
    arrow((xf, yb_), (xf, y2 + BH / 2)); arrow((xe, yb_), (xe, y2 + BH / 2))
    box(*F, y2, "local Fisher analysis:\nidentifiability", fc="white", out=True)
    box(*C, y2, "least-squares calibration:\nfitted parameters")
    arrow((C[1], y2), (Hh[0], y2))
    box(*Hh, y2, "held-out\npassive laxity", fc="white", out=True)
    # intended surgical use
    ys = top - 1.42
    panel(0.0, ys, "intended surgical use", dashed=True)
    y3 = ys / 2 - 0.07
    S = ((0.55, 2.05), (2.45, 3.95), (4.35, 6.36))
    for k, s_ in enumerate(("instrumented trial\nexamination", "model update", "predict effects of an adjustment\n(e.g., insert thickness)")):
        box(*S[k], y3, s_, fc=(F_IN, F_PROC, "white")[k], out=(k == 2))
        if k:
            arrow((S[k - 1][1], y3), (S[k][0], y3))
    save(fig, "fig1_overview")


# ---------------------------------------------------------------- figure S2
def figS2() -> None:
    """Forward behavior: neutral pose, ligament forces, gaps, and laxity bands."""
    fw = np.load(RES / "forward" / "forward.npz")
    tr = np.load(RES / "data" / "train.npz")
    fig, axs, _ = grid(2, 3)   # default row spacing leaves room for the top row's flexion labels
    flex, Q, F = fw["flex"], fw["Q"], fw["F"]
    ax = axs[0, 0]
    ax.plot(flex, Q[:, 0], color=HUE["AP"], label=r"$u_\mathrm{AP}$")
    ax.plot(flex, np.degrees(Q[:, 4]), color=HUE["IE"], label=r"$\gamma$")
    ax.plot(flex, np.degrees(Q[:, 3]), color=HUE["VV"], label=r"$\beta$")
    ax.set_xlabel(r"flexion $\alpha$ [$^\circ$]"); ax.set_ylabel(r"pose [mm, $^\circ$]")
    ax.set_xlim(0, 120); ax.set_xticks([0, 60, 120]); ax.set_ylim(0, 20); ax.set_yticks([0, 5, 10, 15, 20])
    ax.legend(loc="upper left"); ax.set_title("neutral pose", fontsize=12); letter(ax, "a")
    ax = axs[0, 1]
    names = list(fw["names"])
    for g in GROUPS:
        sel = [i for i, n in enumerate(names) if BUNDLES[n][0] == g]
        ax.plot(flex, F[:, sel].sum(1), color=HUE[g], label=GLAB[g])
    ax.set_xlabel(r"flexion $\alpha$ [$^\circ$]"); ax.set_ylabel(r"force $F$ [N]")
    ax.set_xlim(0, 120); ax.set_xticks([0, 60, 120]); ax.set_ylim(0, 150); ax.set_yticks([0, 50, 100, 150])
    ax.legend(loc="upper right"); ax.set_title("neutral ligament force", fontsize=12); letter(ax, "b")
    feats = list(tr["features"]); Y = tr["y"][tr["ok"]]
    fl = np.array([0, 30, 60, 90])

    def band(ax: plt.Axes, key: str, hue: str, label: str | None = None) -> None:
        """5th-95th percentile band and median of one output over flexion (characterization knees)."""
        idx = [feats.index(f"{key}@{f}") for f in fl]
        lo, med, hi = np.percentile(Y[:, idx], [5, 50, 95], axis=0)
        ax.fill_between(fl, lo, hi, color=shade(hue, 0.15), lw=0, alpha=0.8)
        ax.plot(fl, med, color=hue, label=label)

    ax = axs[0, 2]
    band(ax, "gapM", HUE["gapM"], "medial"); band(ax, "gapL", HUE["gapL"], "lateral")
    ax.set_xlabel(r"flexion $\alpha$ [$^\circ$]"); ax.set_ylabel(r"gap $g$ [mm]")
    # small negative gaps are elastic-foundation overlap, so the axis starts below zero
    ax.set_xlim(0, 90); ax.set_xticks([0, 30, 60, 90]); ax.set_ylim(-0.5, 8); ax.set_yticks([0, 2, 4, 6, 8])
    ax.legend(loc="upper left"); ax.set_title("gap, 100 N distraction", fontsize=12); letter(ax, "c")
    specs = [(("ant", "post"), "AP", r"translation $\Delta u_\mathrm{AP}$ [mm]", (-16, 16), [-16, -8, 0, 8, 16],
              "AP laxity, 100 N", "d"),
             (("var", "val"), "VV", r"rotation $\Delta\beta$ [$^\circ$]", (-16, 16), [-16, -8, 0, 8, 16],
              "VV laxity, 10 N m", "e"),
             (("int", "ext"), "IE", r"rotation $\Delta\gamma$ [$^\circ$]", (-40, 40), [-40, -20, 0, 20, 40],
              "IE laxity, 3 N m", "f")]
    for ax, (pair, key, lab, lim, ticks, title, s) in zip(axs[1], specs):
        for t in pair:
            band(ax, t, HUE[key])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(r"flexion $\alpha$ [$^\circ$]"); ax.set_ylabel(lab)
        ax.set_xlim(0, 90); ax.set_xticks([0, 30, 60, 90]); ax.set_ylim(*lim); ax.set_yticks(ticks)
        ax.set_title(title, fontsize=12); letter(ax, s)
    # every panel keeps its own flexion range (0-120 deg for the neutral sweep, 0-90 deg for the examination)
    # and shows its own flexion ticks and label
    save(fig, "figS2_forward")


# ---------------------------------------------------------------- figure 2
CAL = ("#B8C4CC", "#5F7A8C", "#1F3442")     # calibration conditions: gaps only, full examination, true attachment sites
GROUP_LABEL = {"MCL": "MCL", "LCL": "LCL", "PCL": "PCL", "CAP": "CAP"}   # as in the parameter subscripts


def heat(ax: plt.Axes, M: np.ndarray, rows: list[str], cols: list[str], cmap: Colormap,
         norm: Normalize, rot: float = 0.0, aspect: str = "equal") -> AxesImage:
    """Annotated heat map with values printed in each cell."""
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect=aspect)
    ax.set_anchor("NW")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(M[i, j]) >= 0.6 else "black")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9, rotation=rot, ha="right" if rot else "center", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9)
    ax.tick_params(top=False, right=False, length=0)
    ax.set_xticks(np.arange(-0.5, M.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0]), minor=True)
    ax.grid(which="minor", color="k", lw=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    return im


def colorbar(fig: plt.Figure, ax: plt.Axes, im: AxesImage, bounds: np.ndarray) -> None:
    """Abaqus-style contour legend: stacked level boxes with signed values at the level boundaries."""
    ax.apply_aspect()
    p = ax.get_position()
    W = fig.get_figwidth()
    cax = fig.add_axes([p.x1 + 0.10 / W, p.y0, 0.14 / W, p.height])
    cmap, n = im.get_cmap(), len(bounds) - 1
    for k in range(n):
        cax.add_patch(plt.Rectangle((0, k), 1, 1, fc=cmap(k / (n - 1)), ec="black", lw=0.6))
    cax.set_xlim(0, 1); cax.set_ylim(0, n)
    cax.set_xticks([]); cax.set_yticks(range(n + 1))
    step = 1 if p.height * fig.get_figheight() > 1.6 else 2   # thin out labels on a short legend
    lab = lambda b: f"{b:.1f}".replace("-", "$-$")
    cax.set_yticklabels([lab(b) if k % step == 0 else "" for k, b in enumerate(bounds)], fontsize=8)
    cax.yaxis.tick_right()
    # right-align the labels so that the digits line up whether or not a minus sign is present
    r = fig.canvas.get_renderer()
    wmax = max(t.get_window_extent(r).width for t in cax.get_yticklabels()) * 72 / fig.dpi
    for t in cax.get_yticklabels():
        t.set_horizontalalignment("right")
    cax.tick_params(axis="y", length=3, width=0.6, direction="out", pad=2 + wmax, left=False, right=True)
    for sp in cax.spines.values():
        sp.set_visible(False)


def param_axis(ax: plt.Axes, y_bar: float, y_lab: float) -> None:
    """Two-level parameter axis: k and reference strain under each ligament group, with the group's color bar."""
    ax.set_xticks(range(8))
    ax.set_xticklabels([r"$k$", r"$\varepsilon_\mathrm{r}$"] * 4, fontsize=9)
    tr = ax.get_xaxis_transform()
    for i, g in enumerate(GROUPS):
        ax.plot([2 * i - 0.42, 2 * i + 1.42], [y_bar, y_bar], color=HUE[g], lw=2.2, transform=tr, clip_on=False,
                solid_capstyle="butt")
        ax.text(2 * i + 0.5, y_lab, GROUP_LABEL[g], fontsize=9, ha="center", va="top", transform=tr)


def fig2() -> None:
    """Fisher identifiability index by measurement set (grouped rows, two-level parameter axis) and
    stiffness-strain correlation as a heat map (ligament group by measurement set)."""
    idf = json.loads((RES / "identifiability" / "summary.json").read_text())
    rows = list(SUBSETS)
    A = np.array([idf["subsets"][r]["ident_median"] for r in rows])
    cell = 0.235
    ha_, wa = A.shape[0] * cell, A.shape[1] * cell
    xa, yb = 1.92, 0.62
    W, H = WIDTH, yb + ha_ + 0.36
    fig = plt.figure(figsize=(W, H))
    ax0 = fig.add_axes([xa / W, yb / H, wa / W, ha_ / H])
    cmap, norm, bounds = sequential_levels()
    im = heat(ax0, A, [SUBLAB.get(r_, r_) for r_ in rows], [""] * 8, cmap, norm)
    param_axis(ax0, -0.075, -0.09)
    ax0.tick_params(axis="x", pad=1.5)
    # protocol families: gaps only, added laxity tests, full examination at fewer or all flexion angles
    fam = (("gaps", 0, 1), ("laxity\ntests", 2, 5), ("full\nexamination", 6, 8))
    for y_ in (1.5, 5.5):
        ax0.axhline(y_, color="k", lw=1.3)
    for x_ in (1.5, 3.5, 5.5):
        ax0.axvline(x_, color="k", lw=1.3)
    ax0.add_patch(plt.Rectangle((-0.5, 7.5), 8, 1, fill=False, ec="k", lw=2.2, zorder=5, clip_on=False))
    trf = ax0.get_yaxis_transform()
    xf = -1.04 / wa
    for name, r0, r1 in fam:
        # one bracket per family, with short end ticks and a clear gap between neighboring families
        xt = xf + 0.06 / wa
        ax0.plot([xt, xf, xf, xt], [r0 - 0.40, r0 - 0.40, r1 + 0.40, r1 + 0.40], color="#606060", lw=0.8,
                 transform=trf, clip_on=False)
        ax0.text(xf - 0.05 / wa, (r0 + r1) / 2, name, fontsize=9.5, ha="right", va="center", color="#303030",
                 transform=trf, linespacing=0.95)
    ax0.set_title("Fisher identifiability index", fontsize=12)
    colorbar(fig, ax0, im, bounds)
    letter(ax0, "a"); ax0.texts[-1].set_position((-(xa - 0.02) * 72, 4))
    # B: correlation heat map
    names = ("Gaps", "Gaps+VV", "All")
    Cm = np.array([[np.array(idf["subsets"][n]["corr_median"])[2 * i, 2 * i + 1] for n in names] for i in range(4)])
    xb = xa + wa + 0.96   # panel B follows the colorbar of A closely
    ax = fig.add_axes([xb / W, yb / H, 1.00 / W, ha_ / H])   # same height and baseline as panel A
    colors = [mix("#FFFFFF", HUE["slate"], f) for f in np.linspace(1.0, 0.0, 10)]
    cmapb = ListedColormap(colors); boundsb = np.linspace(-1, 0, 11)
    imb = heat(ax, Cm, [GROUP_LABEL[g] for g in GROUPS], [SUBLAB.get(n, n) for n in names], cmapb,
               BoundaryNorm(boundsb, 10), rot=45, aspect="auto")
    for t_, g in zip(ax.get_yticklabels(), GROUPS):
        t_.set_color(HUE[g])
    ax.set_title(r"$\rho(\log k, \varepsilon_\mathrm{r})$", fontsize=12)
    colorbar(fig, ax, imb, boundsb)
    letter(ax, "b"); ax.texts[-1].set_position((-40, 4))
    save(fig, "fig2_identifiability")


# ---------------------------------------------------------------- figure 3
def fig3() -> None:
    """Least-squares calibration: parameter error by calibration condition (top) and held-out passive laxity error
    grouped by the attachment sites used for prediction (bottom), on the saved common knee cohort."""
    ho = np.load(RES / "lsq" / "heldout.npz")
    T = ho["theta_true"]
    fits = [("gaps", "gaps-only fits,\nnominal attachment sites", CAL[0]),
            ("nominal", "full-examination fits,\nnominal attachment sites", CAL[1]),
            ("known", "full-examination fits,\ntrue attachment sites", CAL[2])]
    W, H = WIDTH, 4.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.62 / W, 2.78 / H, 3.75 / W, 1.40 / H])
    x = np.arange(8)
    for o, (key, _, c) in zip((-0.27, 0, 0.27), fits):
        e = ho[f"theta_{key}"] - T
        ax.bar(x + o, np.sqrt((e ** 2).mean(0)), width=0.27, color=c, edgecolor="k", lw=0.4)
    e0 = np.sqrt(((T - 0.5) ** 2).mean(0))
    for j in range(8):
        ax.plot([j - 0.42, j + 0.42], [e0[j]] * 2, color="k", lw=1.4, ls="-", zorder=3)
    ax.annotate("prior\ncenter", xy=(7.42, e0[7]), xytext=(7.75, e0[7]), fontsize=8.5, va="center", ha="left",
                annotation_clip=False, linespacing=0.95,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="k", shrinkA=0, shrinkB=0))
    param_axis(ax, -0.115, -0.135)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for x_ in (1.5, 3.5, 5.5):
        ax.axvline(x_, color="#C8C8C8", lw=0.6, zorder=0)
    ax.set_xlim(-0.6, 7.6); ax.set_ylim(0, 0.6); ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_ylabel(r"RMSE $\hat\vartheta$ [-]")
    ax.set_title("parameter error (normalized)", fontsize=12); letter(ax, "a")
    lg = fig.add_axes([4.85 / W, 2.78 / H, 1.6 / W, 1.40 / H]); lg.axis("off")
    lg.legend([Patch(fc=c, ec="k", lw=0.4) for _, _, c in fits], [lab for _, lab, _ in fits],
              loc="center left", fontsize=8.5, handlelength=1.3, labelspacing=0.6)
    # B: held-out errors, rows grouped by the attachment sites used for prediction
    kinds = heldout_kinds(list(ho["h_names"]))
    est = [("prior_center", "prior center", "white", None),
           ("gaps", "gaps-only fits", CAL[0], None),
           ("nominal", "full-examination fits", CAL[1], None),
           ("truth_nominal_geometry", "true parameters", "white", "////"),
           ("known", "full-examination fits", CAL[2], None)]
    ypos = np.array([5.0, 4.0, 3.0, 2.0, 0.4])
    # held-out errors only on knees where every estimator's prediction converged (as in 05_lsq_summary.py)
    common = np.all([ho[f"ok_{e}"] for e, *_ in est], 0) & ho["ok_true"]
    if not common.any():
        raise RuntimeError("No knee has converged held-out predictions for every estimator; Figure 3 cannot be drawn.")
    true = ho["h_true"][common]
    rm = lambda e, idx: np.sqrt(((ho[f"h_{e}"][common][:, idx] - true[:, idx]) ** 2).mean())
    x0, w_, sep, yb_, hb_ = 2.30, 1.30, 0.13, 0.45, 1.70
    axs = [fig.add_axes([(x0 + k * (w_ + sep)) / W, yb_ / H, w_ / W, hb_ / H]) for k in range(3)]
    rotmax = max(rm(e, kinds[k_]) for e, *_ in est for k_ in ("VV", "IE"))   # VV and IE share one rotation axis range
    for k, (a_, kind, unit) in enumerate(zip(axs, ("AP", "VV", "IE"), ("mm", r"$^\circ$", r"$^\circ$"))):
        vals = [rm(e, kinds[kind]) for e, *_ in est]
        for yy, v, (_, _, fc, ht) in zip(ypos, vals, est):
            a_.barh(yy, v, height=0.62, color=fc, edgecolor="k", lw=0.4, hatch=ht)
        if kind == "AP":
            a_.set_xlim(0, 1.18 * max(vals)); a_.xaxis.set_major_locator(plt.MaxNLocator(3))
        else:
            a_.set_xlim(0, 1.18 * rotmax); a_.xaxis.set_major_locator(plt.MultipleLocator(2))
        a_.set_xlabel(f"{kind} RMSE [{unit}]", fontsize=10)
        a_.tick_params(axis="x", labelsize=9)
        a_.set_ylim(-0.3, 5.6); a_.tick_params(axis="y", length=0)
        a_.axhline(1.2, color="#909090", lw=0.6, ls=(0, (3, 2)))
        a_.set_yticks(ypos); a_.set_yticklabels([lab for _, lab, *_ in est] if k == 0 else [], fontsize=9)
    tr = axs[0].get_yaxis_transform()
    xg = -1.30 / w_
    for name, y0_, y1_ in (("nominal\nattachment\nsites", 1.65, 5.35), ("true\nattachment\nsites", -0.15, 0.95)):
        axs[0].plot([xg, xg], [y0_, y1_], color="#606060", lw=0.8, transform=tr, clip_on=False)
        axs[0].text(xg - 0.04, (y0_ + y1_) / 2, name, fontsize=10, ha="right", va="center", color="#303030",
                    transform=tr, linespacing=0.95)
    fig.text((0.62 - 30 / 72) / W, (yb_ + hb_ + 0.12) / H, r"\textbf{B}", fontsize=15, ha="left", va="baseline")   # same x as the letter of A
    fig.text((x0 + 1.5 * w_ + sep) / W, (yb_ + hb_ + 0.10) / H, "held-out prediction error", fontsize=12,
             ha="center", va="baseline")
    save(fig, "fig3_calibration")


if __name__ == "__main__":
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    for w in sys.argv[1:] or ["1", "2", "3", "S2"]:
        globals()[f"fig{w}"]()
        print("figure", w)
