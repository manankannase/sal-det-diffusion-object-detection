"""
make_figures_v3.py — improved versions of the two diagram figures
that show the pedagogical intuition more clearly.

Two outputs:
  - init_comparison.png   :  Random Gaussian init   vs.  CLIP-guided init
  - noise_to_box.png      :  Reverse-diffusion trajectory across 5 timesteps

Author : Manan Kannasey  (CS25MTECH11028) — CS6450 IIT Hyderabad
"""

import os, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.image as mpimg

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUTDIR, exist_ok=True)

# Palette — IIT-H themed
ORANGE       = "#E67E22"
ORANGE_DARK  = "#D35400"
ORANGE_PALE  = "#FDF1E6"
NAVY         = "#1F3A5F"
NAVY_PALE    = "#E8EEF5"
GREY         = "#7F8C8D"
LIGHT_GREY   = "#ECF0F1"
GREEN        = "#27AE60"
RED          = "#C0392B"

# Nice "scene" object palette
OBJ_BLUE   = "#3498DB"
OBJ_GREEN  = "#27AE60"
OBJ_RED    = "#E74C3C"
OBJ_YELLOW = "#F39C12"


def _save(name):
    path = os.path.join(OUTDIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close()
    return path


# =====================================================================
# A reusable "scene" with realistic object placements + a soft background
# =====================================================================
def make_scene():
    """A canonical scene with 4 object regions, used by both figures.
    Returns: list of (cx, cy, w, h, color, label) tuples."""
    return [
        # (cx,   cy,   w,    h,    color,      label)
        (0.27,  0.65, 0.20, 0.32, OBJ_BLUE,   "person"),
        (0.62,  0.32, 0.26, 0.22, OBJ_GREEN,  "car"),
        (0.83,  0.74, 0.13, 0.20, OBJ_RED,    "sign"),
        (0.43,  0.28, 0.14, 0.15, OBJ_YELLOW, "dog"),
    ]


def draw_scene_background(ax, with_labels=False):
    """Draw a soft gradient background and the four GT objects."""
    # Soft sky-to-ground gradient
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    grad = np.tile(grad, (1, 256))
    ax.imshow(grad, extent=(0, 1, 0, 1), origin="lower",
              cmap="Blues_r", alpha=0.08, aspect="auto",
              interpolation="bilinear", zorder=0)

    # Ground "horizon"
    ax.axhline(0.20, color=GREY, lw=0.6, alpha=0.20, zorder=1)

    # GT objects — solid pastel fill, distinct outline
    for cx, cy, w, h, color, label in make_scene():
        ax.add_patch(Rectangle(
            (cx - w/2, cy - h/2), w, h,
            facecolor=color, alpha=0.22,
            edgecolor=color, linewidth=1.6, linestyle="-",
            zorder=2))
        if with_labels:
            ax.text(cx, cy - h/2 - 0.025, label,
                    ha="center", fontsize=7.5, color=color,
                    fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor=color, lw=0.6,
                              boxstyle="round,pad=0.15", alpha=0.85),
                    zorder=3)


def draw_box(ax, cx, cy, w, h, color, alpha=0.7, lw=0.8):
    """Draw a single proposal-box outline."""
    ax.add_patch(Rectangle(
        (cx - w/2, cy - h/2), w, h,
        fill=False, edgecolor=color, linewidth=lw, alpha=alpha, zorder=4))


# =====================================================================
# Figure 1 — Initial-Box Distribution at t = T
# =====================================================================
def fig_init_comparison():
    """Side-by-side, pedagogical comparison of the two init strategies."""
    fig = plt.figure(figsize=(13.5, 6.6))
    gs  = fig.add_gridspec(
        nrows=2, ncols=2,
        height_ratios=[1, 0.18],
        hspace=0.05, wspace=0.10,
        left=0.04, right=0.97, top=0.90, bottom=0.04)

    # ---------- left panel: Vanilla DiffusionDet -----------------------
    ax_l = fig.add_subplot(gs[0, 0])
    draw_scene_background(ax_l, with_labels=True)
    np.random.seed(7)
    K = 30
    cs_random = np.random.rand(K, 4)
    cs_random[:, 2:] = 0.04 + 0.18 * np.random.rand(K, 2)
    for cx, cy, w, h in cs_random:
        draw_box(ax_l, cx, cy, w, h, NAVY, alpha=0.55, lw=0.9)
    ax_l.set_xlim(0, 1); ax_l.set_ylim(0, 1)
    ax_l.set_xticks([]); ax_l.set_yticks([])
    for s in ax_l.spines.values(): s.set_color(NAVY); s.set_linewidth(1.3)
    ax_l.set_title("Vanilla DiffusionDet — Random Gaussian Init",
                   fontsize=12.5, fontweight="bold", color=NAVY, pad=10)

    # caption legend — left
    legend_l = ax_l.legend(handles=[
        Line2D([0], [0], color=NAVY, lw=1.4,
               label=f"$K = 30$ initial boxes  ~  $\\mathcal{{N}}(0,\\mathbf{{I}})$"),
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor=OBJ_BLUE, markeredgecolor=OBJ_BLUE,
               markersize=10, alpha=0.45,
               label="Ground-truth objects"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.18),
       fontsize=9.5, frameon=False, ncol=2)

    # ---------- right panel: SAL-Det CLIP init -------------------------
    ax_r = fig.add_subplot(gs[0, 1])
    draw_scene_background(ax_r, with_labels=True)
    np.random.seed(3)
    objs = make_scene()
    cs_clip = []
    for _ in range(K):
        cx_o, cy_o, w_o, h_o, _, _ = objs[np.random.randint(0, len(objs))]
        cx = cx_o + 0.05 * np.random.randn()
        cy = cy_o + 0.05 * np.random.randn()
        w  = max(0.05, w_o * (0.7 + 0.5 * np.random.rand()))
        h  = max(0.05, h_o * (0.7 + 0.5 * np.random.rand()))
        cs_clip.append([cx, cy, w, h])
    cs_clip = np.clip(np.array(cs_clip), 0.04, 0.96)
    for cx, cy, w, h in cs_clip:
        draw_box(ax_r, cx, cy, w, h, ORANGE_DARK, alpha=0.7, lw=0.9)
    ax_r.set_xlim(0, 1); ax_r.set_ylim(0, 1)
    ax_r.set_xticks([]); ax_r.set_yticks([])
    for s in ax_r.spines.values(): s.set_color(ORANGE_DARK); s.set_linewidth(1.3)
    ax_r.set_title("SAL-Det — CLIP-Guided Semantic Init",
                   fontsize=12.5, fontweight="bold", color=ORANGE_DARK, pad=10)

    legend_r = ax_r.legend(handles=[
        Line2D([0], [0], color=ORANGE_DARK, lw=1.4,
               label="$K = 30$ initial boxes  ~  $\\sigma($Proj$($CLIP$(x)))$"),
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor=OBJ_BLUE, markeredgecolor=OBJ_BLUE,
               markersize=10, alpha=0.45,
               label="Ground-truth objects"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.18),
       fontsize=9.5, frameon=False, ncol=2)

    # ---------- Title and footer take-aways ----------------------------
    fig.suptitle("Initial-Box Distribution at $t = T$  —  before any DDIM step",
                 fontsize=14.5, fontweight="bold", color=NAVY, y=0.97)

    # Footer take-aways spanning both columns
    ax_foot = fig.add_subplot(gs[1, :])
    ax_foot.axis("off")
    ax_foot.text(0.005, 0.55,
                 r"$\bullet$  Boxes scatter uniformly — most fall on background.",
                 fontsize=10.5, color=NAVY)
    ax_foot.text(0.005, 0.10,
                 r"$\bullet$  Reverse diffusion must travel a long trajectory before any object is covered.",
                 fontsize=10.5, color=NAVY)
    ax_foot.text(0.51, 0.55,
                 r"$\bullet$  Boxes already cluster around the four GT objects.",
                 fontsize=10.5, color=ORANGE_DARK)
    ax_foot.text(0.51, 0.10,
                 r"$\bullet$  Reverse diffusion converges in fewer steps   $\Rightarrow$   higher sample efficiency.",
                 fontsize=10.5, color=ORANGE_DARK)

    return _save("init_comparison.png")


# =====================================================================
# Figure 2 — Reverse-diffusion trajectory  z_T -> z_0
# =====================================================================
def fig_noise_to_box():
    """5-frame trajectory of the reverse-diffusion process,
    with annotations explaining what's happening at each timestep."""
    fig = plt.figure(figsize=(15.0, 6.4))
    gs  = fig.add_gridspec(
        nrows=2, ncols=5,
        height_ratios=[1, 0.12],
        wspace=0.06, hspace=0.05,
        left=0.025, right=0.985, top=0.74, bottom=0.05)

    np.random.seed(11)
    objs = make_scene()
    K = 28

    # initial random distribution
    init = np.random.rand(K, 4)
    init[:, 2:] = 0.06 + 0.18 * np.random.rand(K, 2)

    # final tight predictions, clustered exactly on objects
    final = []
    per_obj = K // len(objs)
    for cx_o, cy_o, w_o, h_o, _, _ in objs:
        for _ in range(per_obj):
            final.append([
                cx_o + 0.015 * np.random.randn(),
                cy_o + 0.015 * np.random.randn(),
                w_o * (0.96 + 0.05 * np.random.rand()),
                h_o * (0.96 + 0.05 * np.random.rand()),
            ])
    final = np.array(final[:K])

    # match each init box to a final box (for a smooth interpolation)
    matches = []
    used = set()
    for i in range(K):
        d = np.array([
            (init[i,0] - f[0])**2 + (init[i,1] - f[1])**2
            if j not in used else 1e9
            for j, f in enumerate(final)])
        j = int(np.argmin(d))
        matches.append(j); used.add(j)
    matched = final[matches]

    titles = [
        ("$t = T$",     "pure noise",            "all $K$ boxes from $\\mathcal{N}(0,\\mathbf{I})$"),
        ("$t = 3T/4$",  "first DDIM step",       "boxes start drifting toward objects"),
        ("$t = T/2$",   "midway",                "many boxes cluster, but still loose"),
        ("$t = T/4$",   "late refinement",       "tight overlap with ground truth"),
        ("$t = 0$",     "final prediction",      "after NMS — one tight box per object"),
    ]

    fracs = [0.0, 0.25, 0.5, 0.78, 1.0]

    for col, ((t_lbl, sub_lbl, hint), f) in enumerate(zip(titles, fracs)):
        ax = fig.add_subplot(gs[0, col])
        draw_scene_background(ax, with_labels=False)

        # number of "live" boxes shrinks as we converge (renewal effect)
        alive = K if col < 4 else len(objs)

        if col < 4:
            cs = (1 - f) * init + f * matched
            colors = [ORANGE_DARK] * alive
            alphas = np.linspace(0.45, 0.85, alive)
            lws    = np.linspace(0.9, 1.6, alive)
        else:
            # final prediction — only K_objects = 4 tight boxes
            cs = matched[:alive]
            # but use only the *best* boxes (closest to GT centres)
            best = []
            for cx_o, cy_o, w_o, h_o, _, _ in objs:
                d = np.array([(b[0]-cx_o)**2 + (b[1]-cy_o)**2 for b in matched])
                best.append(matched[int(np.argmin(d))])
            cs = np.array(best)
            colors = [ORANGE_DARK] * len(cs)
            alphas = [1.0] * len(cs)
            lws    = [3.4] * len(cs)   # thicker so the final boxes pop on the GT pastel

        for i, (cx, cy, w, h) in enumerate(cs):
            draw_box(ax, cx, cy, w, h, colors[i], alpha=alphas[i], lw=lws[i])

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(NAVY); s.set_linewidth(1.0)

        # title block above each panel
        ax.set_title(t_lbl, fontsize=12.5, fontweight="bold", color=NAVY,
                     pad=22)
        ax.text(0.5, 1.025, sub_lbl, transform=ax.transAxes,
                ha="center", va="bottom",
                fontsize=9.5, color=ORANGE_DARK, style="italic")

        # caption hint underneath
        ax_h = fig.add_subplot(gs[1, col]); ax_h.axis("off")
        ax_h.text(0.5, 0.5, hint, transform=ax_h.transAxes,
                  ha="center", va="center",
                  fontsize=9, color=GREY, wrap=True)

    # arrow banner ABOVE the panels — sits in the top portion of the canvas
    ax_band = fig.add_axes([0.025, 0.86, 0.96, 0.10])
    ax_band.axis("off")
    ax_band.set_xlim(0, 1); ax_band.set_ylim(0, 1)
    ax_band.add_patch(FancyArrowPatch(
        (0.005, 0.5), (0.995, 0.5),
        arrowstyle="-|>", mutation_scale=22, lw=2.4,
        color=ORANGE_DARK, transform=ax_band.transAxes))
    ax_band.text(0.5, 0.5,
                 "Reverse diffusion   $\\mathbf{z}_T \\rightarrow \\mathbf{z}_0$   (denoising direction)",
                 transform=ax_band.transAxes,
                 ha="center", va="center", fontsize=12.5, fontweight="bold",
                 color=NAVY,
                 bbox=dict(facecolor="white", edgecolor=NAVY, lw=1.0,
                           boxstyle="round,pad=0.5"))
    return _save("noise_to_box.png")


# =====================================================================
if __name__ == "__main__":
    print("Wrote:", fig_init_comparison())
    print("Wrote:", fig_noise_to_box())
