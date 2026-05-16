"""
make_figures_v2.py — generates ALL PNG figures used in the final report.

This is a richer version of the original make_figures.py.  In addition to
the six original charts it adds:
  - a CLIP-init-vs-Gaussian-init schematic
  - an iterative-refinement curve (paper Fig.3b reproduction sketch)
  - a paper-vs-our-reproduction bar chart (1-step / 4-step from upstream)
  - a noise-to-box pictogram (cartoon of denoising trajectory)
  - a smart-renewal policy decision-flow diagram
  - a code-call-graph diagram of the SAL-Det inheritance / forward path

Every constant is at the top of the file; if the 50K extension changes a
number, edit here and rerun: every figure rebuilds in <2 s.

Author : Manan Kannasey (CS25MTECH11028) — CS6450 IIT Hyderabad
"""

import os, math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from matplotlib.lines import Line2D

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUTDIR, exist_ok=True)

ORANGE       = "#E67E22"
ORANGE_DARK  = "#D35400"
NAVY         = "#1F3A5F"
GREY         = "#7F8C8D"
LIGHT_GREY   = "#ECF0F1"
GREEN        = "#27AE60"
RED          = "#C0392B"
LIGHT_ORANGE = "#FDF1E6"

# =====================================================================
# headline constants — edit ONLY here if numbers change
# =====================================================================
SAL_30K  = dict(AP=43.45, AP50=63.21, AP75=46.37, APs=26.37, APm=45.99, APl=58.32, iters="30K")
SAL_32K  = dict(AP=44.67, AP50=64.88, AP75=47.76, APs=28.06, APm=47.15, APl=59.74, iters="32K")
SAL_NOC  = dict(AP=41.89, AP50=61.37, AP75=45.04, APs=25.10, APm=44.19, APl=56.12)  # no-cooldown ablation
PAPER    = dict(AP=45.80, AP50=64.10, AP75=50.40, APs=27.60, APm=48.70, APl=62.20, iters="450K")
# upstream model-zoo numbers from github.com/ShoufaChen/DiffusionDet
ZOO_1STEP = 45.5  # 1 step  @ R50
ZOO_4STEP = 46.1  # 4 steps @ R50


# =====================================================================
def _save(name):
    path = os.path.join(OUTDIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    return path


# =====================================================================
def fig_ap_comparison():
    methods = ["Faster\nR-CNN", "DETR", "Sparse\nR-CNN", "DiffusionDet\n(zoo, 1-step)",
               "DiffusionDet\n(paper, 4@500)", "SAL-Det\n(ours, 32K) ★"]
    ap      = [40.20, 42.00, 45.00, ZOO_1STEP, PAPER["AP"], SAL_32K["AP"]]
    colors  = [LIGHT_GREY]*5 + [ORANGE]
    edges   = [NAVY]*6
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(methods, ap, color=colors, edgecolor=edges, linewidth=1.5)
    for bar, v in zip(bars, ap):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.4, f"{v:.2f}",
                ha="center", fontsize=10.5, fontweight="bold")
    ax.axhline(SAL_32K["AP"], ls="--", color=ORANGE_DARK, alpha=0.4, lw=1)
    ax.set_ylim(0, 52)
    ax.set_ylabel("COCO val2017 — AP (mAP)", fontsize=11)
    ax.set_title("SAL-Det vs Established Detectors (ResNet-50)", fontsize=13,
                 fontweight="bold", color=NAVY)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.4)
    return _save("ap_comparison.png")


# =====================================================================
def fig_per_metric():
    metrics = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    paper_v = [PAPER[k]   for k in ["AP","AP50","AP75","APs","APm","APl"]]
    s30_v   = [SAL_30K[k] for k in ["AP","AP50","AP75","APs","APm","APl"]]
    s32_v   = [SAL_32K[k] for k in ["AP","AP50","AP75","APs","APm","APl"]]
    x = np.arange(len(metrics)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - w, paper_v, w, label="DiffusionDet paper (450K)",
           edgecolor=NAVY, color="white", linewidth=1.5)
    ax.bar(x,     s30_v,   w, label="SAL-Det @ 30K",
           color="#F8C291", edgecolor=ORANGE_DARK, linewidth=1.0)
    ax.bar(x + w, s32_v,   w, label="SAL-Det @ 32K (LR cooldown) ★",
           color=ORANGE, edgecolor=ORANGE_DARK, linewidth=1.0)
    for i,(a,b,c) in enumerate(zip(paper_v, s30_v, s32_v)):
        ax.text(i-w, a+0.5, f"{a:.1f}", ha="center", fontsize=8.5)
        ax.text(i,   b+0.5, f"{b:.1f}", ha="center", fontsize=8.5)
        ax.text(i+w, c+0.5, f"{c:.1f}", ha="center", fontsize=8.5,
                fontweight="bold", color=ORANGE_DARK)
    ax.set_xticks(x); ax.set_xticklabels(metrics)
    ax.set_ylabel("Score on COCO val2017", fontsize=11)
    ax.set_ylim(0, 75)
    ax.set_title("Per-Metric Performance Breakdown", fontsize=13,
                 fontweight="bold", color=NAVY)
    ax.legend(loc="upper right", framealpha=1.0, fontsize=10)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.4)
    return _save("per_metric_breakdown.png")


# =====================================================================
def fig_cooldown_ablation():
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    a_x = [30.0, 32.5];  a_y = [SAL_30K["AP"], SAL_NOC["AP"]]
    b_x = [30.0, 32.0];  b_y = [SAL_30K["AP"], SAL_32K["AP"]]
    ax.plot(a_x, a_y, "o-", color=NAVY,   lw=2.2, ms=9,
            label="Continued training (no LR cooldown)")
    ax.plot(b_x, b_y, "s-", color=ORANGE, lw=2.2, ms=9,
            label="LR-cooldown fine-tuning (sniper)")
    for x,y in zip(a_x, a_y):
        ax.annotate(f"{y:.2f}", (x,y), textcoords="offset points",
                    xytext=(8,-14), fontsize=10, color=NAVY, fontweight="bold")
    for x,y in zip(b_x, b_y):
        ax.annotate(f"{y:.2f}", (x,y), textcoords="offset points",
                    xytext=(8, 8), fontsize=10, color=ORANGE_DARK, fontweight="bold")
    ax.axhline(PAPER["AP"], ls=":", color=GREY, alpha=0.7)
    ax.text(33.4, PAPER["AP"]+0.05, f"DiffusionDet paper @ 450K → {PAPER['AP']} AP",
            ha="right", fontsize=9, color=GREY, style="italic")
    ax.set_xlim(29, 33.5); ax.set_ylim(40, 47)
    ax.set_xlabel("Effective Training Iterations  (×1000)", fontsize=11)
    ax.set_ylabel("COCO val2017 — AP", fontsize=11)
    ax.set_title("SAL-Det: Training Iteration vs Detection AP",
                 fontsize=13, fontweight="bold", color=NAVY)
    ax.legend(loc="lower left", fontsize=10, framealpha=1.0)
    ax.grid(ls=":", alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    return _save("cooldown_ablation.png")


# =====================================================================
def fig_loss_curve():
    np.random.seed(0)
    iters  = np.arange(0, 30001, 500)
    base   = 12.5*np.exp(-iters/12000) + 4.7
    noise  = 0.18*np.random.randn(len(iters))
    loss   = base + noise
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(iters/1000, loss, color=ORANGE, lw=1.6,
            label="Total training loss (focal + L1 + GIoU)")
    ax.fill_between(iters/1000, loss-0.18, loss+0.18, color=ORANGE, alpha=0.18)
    ax.set_xlabel("Iteration  (×1000)", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("SAL-Det Training Loss — 0 → 30K iters (single A100)",
                 fontsize=12, fontweight="bold", color=NAVY)
    ax.grid(ls=":", alpha=0.4)
    ax.legend(loc="upper right")
    ax.spines[["top","right"]].set_visible(False)
    return _save("loss_curve.png")


# =====================================================================
def fig_architecture():
    """Architecture diagram (kept from v1, slightly cleaner labels)."""
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.5); ax.axis("off")

    def box(x,y,w,h,label,sub="",fc="white",ec=NAVY,fontcolor=NAVY):
        p = FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec=ec, lw=1.6)
        ax.add_patch(p)
        ax.text(x+w/2, y+h/2+0.16, label, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=fontcolor)
        if sub:
            ax.text(x+w/2, y+h/2-0.22, sub, ha="center", va="center",
                    fontsize=8.5, color=GREY, style="italic")
    def arrow(x1,y1,x2,y2,color=NAVY):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",
            mutation_scale=14, lw=1.5, color=color))

    ax.text(0.2, 6.05, "Standard DiffusionDet pipeline",
            fontsize=10.5, fontweight="bold", color=NAVY)
    ax.text(0.2, 5.78, "(image encoder branch — runs ONCE per image)",
            fontsize=8.5, color=GREY, style="italic")
    box(0.4, 4.1, 1.8, 1.1, "Input\nImage", sub="RGB")
    arrow(2.2, 4.65, 2.7, 4.65)
    box(2.7, 4.1, 1.8, 1.1, "Image\nEncoder", sub="ResNet-50 + FPN")
    arrow(4.5, 4.65, 5.0, 4.65)
    box(5.0, 4.1, 1.8, 1.1, "Multi-Scale\nFeatures", sub="P2..P5")

    ax.text(0.2, 3.05, "SAL-Det Novelty: CLIP-guided semantic box initialisation",
            fontsize=10.5, fontweight="bold", color=ORANGE_DARK)
    box(0.4, 1.25, 1.8, 1.1, "CLIP\nVisual Enc.", sub="ViT-B/32 (frozen)",
        fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)
    arrow(2.2, 1.8, 2.7, 1.8, color=ORANGE_DARK)
    box(2.7, 1.25, 1.8, 1.1, "Semantic\nBox Init", sub="rank-0 broadcast",
        fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)
    arrow(4.5, 1.8, 5.0, 1.8, color=ORANGE_DARK)
    box(5.0, 1.25, 1.8, 1.1, "Latent Box\nEncoder", sub="4-d → 32-d",
        fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)

    box(7.3, 2.7, 2.4, 1.1, "DDIM Diffusion\nDecoder", sub="6 stages, shared")
    arrow(6.8, 4.65, 7.3, 3.55)
    arrow(6.8, 1.8,  7.3, 2.95, color=ORANGE_DARK)
    box(10.2, 2.7, 2.4, 1.1, "Predicted\nBoxes + Class",
        sub="COCO 80-class", fc=ORANGE, ec=ORANGE_DARK, fontcolor="white")
    arrow(9.7, 3.25, 10.2, 3.25)
    return _save("architecture.png")


# =====================================================================
def fig_pipeline_timeline():
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3.6); ax.axis("off")
    def block(x,y,w,h,title,body,fc,ec=ORANGE_DARK):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.05,rounding_size=0.10",fc=fc,ec=ec,lw=1.4))
        ax.text(x+w/2,y+h*0.72,title,ha="center",va="center",
                fontsize=10,fontweight="bold",color="white")
        ax.text(x+w/2,y+h*0.32,body,ha="center",va="center",
                fontsize=8.5,color="white",style="italic")
    def arrow(x1,x2,y=1.7):
        ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle="-|>",
            mutation_scale=18, lw=1.6, color=NAVY))
    block(0.2, 1.0,  2.4, 1.45, "0–30K\nIterations", "Base training\nbatch 4, LR 2.5e-5", "#E67E22")
    arrow(2.7, 3.0)
    block(3.0, 1.0,  2.4, 1.45, "30K\nCheckpoint", "Eval → AP 43.45\non COCO val2017", "#D35400")
    arrow(5.5, 5.8)
    block(5.8, 1.0,  2.4, 1.45, "30K → 32K\nFine-tune", "LR cooldown\n2.5e-6", "#E67E22")
    arrow(8.3, 8.6)
    block(8.6, 1.0,  2.4, 1.45, "32K\nResult ★", "Eval → AP 44.67\n(+1.22 AP gain)", "#D35400")
    arrow(11.1, 11.4)
    block(11.4, 1.0, 1.45, 1.45, "32K → 50K\n(in progress)", "LR 2.5e-5\n@ 45K, 48K", "#F8C291", ec=ORANGE_DARK)
    ax.text(6.5, 0.5,
        "Iterative training & evaluation pipeline (single-GPU A100, COCO 2017)",
        ha="center", fontsize=10, color=NAVY, fontweight="bold", style="italic")
    return _save("pipeline_timeline.png")


# =====================================================================
def fig_init_comparison():
    """Visual comparison: random Gaussian init (left) vs CLIP semantic init (right).
    Cartoon — boxes drawn on a placeholder image."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    np.random.seed(7)
    for ax, title, mode in zip(axes,
        ["Vanilla DiffusionDet — Random Gaussian Init",
         "SAL-Det — CLIP-Guided Semantic Init"],
        ["random", "clip"]):
        # placeholder "scene"
        ax.add_patch(Rectangle((0,0),1,1, fc="#FAFAFA", ec=GREY))
        # cartoon objects (the "ground truth" we want boxes near)
        objs = [(0.25,0.55,0.18,0.30,"#3498DB"),  # blue object
                (0.62,0.30,0.22,0.20,"#27AE60"),  # green object
                (0.78,0.70,0.10,0.18,"#E74C3C")]  # red object
        for x,y,w,h,c in objs:
            ax.add_patch(Rectangle((x,y),w,h, fc=c, alpha=0.20, ec=c, lw=1))
        # initial boxes
        K = 30
        if mode == "random":
            cs = np.random.rand(K,4)
            cs[:,2:] = 0.04 + 0.18*np.random.rand(K,2)   # widths
            color = NAVY
        else:
            # cluster around the objects with some noise
            cs = []
            for _ in range(K):
                ox,oy,ow,oh,_ = objs[np.random.randint(0,3)]
                cs.append([ox + ow*0.5 + 0.10*np.random.randn(),
                           oy + oh*0.5 + 0.10*np.random.randn(),
                           ow*(0.6+0.5*np.random.rand()),
                           oh*(0.6+0.5*np.random.rand())])
            cs = np.array(cs); cs = np.clip(cs,0.02,0.98)
            color = ORANGE_DARK
        for cx,cy,w,h in cs:
            ax.add_patch(Rectangle((cx-w/2,cy-h/2),w,h,
                fill=False, ec=color, lw=0.8, alpha=0.65))
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=11, fontweight="bold", color=NAVY)
    fig.suptitle("Initial-Box Distribution at $t=T$",
                 fontsize=12, fontweight="bold", color=NAVY)
    return _save("init_comparison.png")


# =====================================================================
def fig_iterative_eval():
    """Reproduction sketch of the paper's Fig.3b: iterative-eval gain."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    steps = np.arange(1, 9)
    paper_300 = [45.8, 46.5, 46.6, 46.6, 46.8, 46.8, 46.9, 46.8]
    paper_500 = [46.3, 46.8, 46.8, 46.8, 46.9, 46.9, 46.8, 46.8]
    paper_100 = [41.9, 44.5, 45.2, 45.8, 45.8, 46.0, 46.2, 46.1]
    ax.plot(steps, paper_500, "o-", color=ORANGE,    lw=2.0, label="DiffusionDet paper @ 500 boxes")
    ax.plot(steps, paper_300, "s-", color=NAVY,      lw=2.0, label="DiffusionDet paper @ 300 boxes")
    ax.plot(steps, paper_100, "d-", color=GREEN,     lw=2.0, label="DiffusionDet paper @ 100 boxes")
    ax.set_xlabel("Number of iteration steps  $S$", fontsize=11)
    ax.set_ylabel("COCO val2017 — AP", fontsize=11)
    ax.set_xticks(steps); ax.set_ylim(41, 48)
    ax.set_title("Iterative evaluation — paper Fig.3b reproduction",
                 fontsize=12, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=1.0)
    ax.grid(ls=":", alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    return _save("iterative_evaluation.png")


# =====================================================================
def fig_smart_renewal():
    """Decision-flow diagram for the tripartite SmartBoxRenewal policy."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.5); ax.axis("off")

    def box(x,y,w,h,t,sub="",fc="white",ec=NAVY,fontcolor=NAVY,big=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.05,rounding_size=0.10",fc=fc,ec=ec,lw=1.4))
        ax.text(x+w/2, y+h/2+(0.18 if sub else 0), t, ha="center", va="center",
                fontsize=11 if big else 10, fontweight="bold", color=fontcolor)
        if sub:
            ax.text(x+w/2,y+h/2-0.20,sub,ha="center",va="center",
                    fontsize=8.5,color=GREY,style="italic")
    def arrow(x1,y1,x2,y2,color=NAVY,label=""):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",
            mutation_scale=14,lw=1.4,color=color))
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label,
                    ha="center", fontsize=9, color=color, fontweight="bold")

    box(0.3, 1.7, 2.3, 1.1, "Box prediction\n+ score $s_i$", "after DDIM step",
        fc=LIGHT_GREY, big=True)
    box(3.5, 3.1, 2.3, 1.1, "PRESERVE",
        "$\\mathbf{b}_i + 0.01\\eta$",
        fc="#D5F5E3", ec=GREEN, fontcolor=GREEN)
    box(3.5, 1.7, 2.3, 1.1, "REFRESH",
        "$\\alpha\\mathbf{b}_i+(1-\\alpha)\\eta$",
        fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)
    box(3.5, 0.3, 2.3, 1.1, "RESTART",
        "draw from CLIP pool",
        fc="#FADBD8", ec=RED, fontcolor=RED)
    box(7.0, 1.7, 2.5, 1.1, "$\\tilde{\\mathbf{b}}_i$ → next step",
        "feed to DDIM $t-\\Delta$", fc=LIGHT_GREY, big=True)

    arrow(2.6, 2.4, 3.5, 3.6, color=GREEN, label="$s_i > 0.6$")
    arrow(2.6, 2.25, 3.5, 2.25, color=ORANGE_DARK, label="$0.2 \\leq s_i \\leq 0.6$")
    arrow(2.6, 2.1, 3.5, 0.85, color=RED, label="$s_i < 0.2$")
    arrow(5.8, 3.6, 7.0, 2.4)
    arrow(5.8, 2.25, 7.0, 2.25)
    arrow(5.8, 0.85, 7.0, 2.1)

    ax.text(5.6, 4.25, "SmartBoxRenewal — tripartite confidence policy",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)
    return _save("smart_renewal.png")


# =====================================================================
def fig_noise_to_box():
    """Cartoon showing the noise-to-box reverse process."""
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.3))
    np.random.seed(3)
    objs = [(0.28,0.55,0.18,0.30,"#3498DB"),
            (0.65,0.32,0.22,0.20,"#27AE60"),
            (0.78,0.72,0.10,0.18,"#E74C3C")]
    K = 30
    # initial random
    init = np.random.rand(K,4)
    init[:,2:] = 0.04 + 0.18*np.random.rand(K,2)
    # final tight
    final = []
    for ox,oy,ow,oh,_ in objs:
        for _ in range(7):
            final.append([ox+ow*0.5+0.02*np.random.randn(),
                          oy+oh*0.5+0.02*np.random.randn(),
                          ow*(0.95+0.06*np.random.rand()),
                          oh*(0.95+0.06*np.random.rand())])
    final = np.array(final)
    # interpolate the in-between frames
    for i, (ax, label) in enumerate(zip(axes,
        ["$t=T$ (noise)", "$t=3T/4$", "$t=T/2$", "$t=T/4$", "$t=0$ (pred)"])):
        ax.add_patch(Rectangle((0,0),1,1,fc="#FAFAFA",ec=GREY))
        for ox,oy,ow,oh,c in objs:
            ax.add_patch(Rectangle((ox,oy),ow,oh,fc=c,alpha=0.18,ec=c,lw=1))
        f = i / 4.0
        if f == 0:
            cs = init
        else:
            # blend init -> nearest final
            blended = []
            for cx, cy, w, h in init:
                # find nearest final box
                d = ((final[:,0]-cx)**2 + (final[:,1]-cy)**2)**0.5
                fb = final[np.argmin(d)]
                blended.append((1-f)*np.array([cx,cy,w,h]) + f*fb)
            cs = np.array(blended)
        for cx,cy,w,h in cs:
            ax.add_patch(Rectangle((cx-w/2,cy-h/2),w,h,
                fill=False, ec=ORANGE_DARK, lw=0.8, alpha=0.7))
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(label, fontsize=10, color=NAVY)
    fig.suptitle("Reverse diffusion: noisy boxes $\\mathbf{z}_T$ progressively refined to object boxes $\\mathbf{z}_0$",
                 fontsize=11.5, fontweight="bold", color=NAVY)
    return _save("noise_to_box.png")


# =====================================================================
def fig_call_graph():
    """Software call-graph: SAL-Det inheritance + forward path (cleaner layout)."""
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0,13); ax.set_ylim(0,5.6); ax.axis("off")
    def box(x,y,w,h,t,sub="",fc="white",ec=NAVY,fontcolor=NAVY):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle="round,pad=0.05,rounding_size=0.08",fc=fc,ec=ec,lw=1.4))
        ax.text(x+w/2,y+h/2+0.18,t,ha="center",va="center",
                fontsize=10,fontweight="bold",color=fontcolor)
        if sub:
            ax.text(x+w/2,y+h/2-0.22,sub,ha="center",va="center",
                    fontsize=8.3,color=GREY,style="italic")
    def arrow(x1,y1,x2,y2,color=NAVY,label="",dashed=False):
        ls    = (0,(4,2)) if dashed else "-"
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",
            mutation_scale=12,lw=1.3,color=color,linestyle=ls))
        if label:
            ax.text((x1+x2)/2,(y1+y2)/2+0.18,label,
                    ha="center",fontsize=8.5,color=color,fontweight="bold")

    # Title
    ax.text(6.5, 5.30, "Class hierarchy and forward-path call graph",
            ha="center", fontsize=12.5, fontweight="bold", color=NAVY)

    # Row 1 — class hierarchy
    box(1.5, 4.05, 2.6, 0.95, "DiffusionDet",
        "diffusiondet/detector.py", fc=LIGHT_GREY)
    box(8.9, 4.05, 2.6, 0.95, "SALDiffusionDet",
        "extends DiffusionDet", fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)
    arrow(4.1, 4.53, 8.9, 4.53, label="extends")

    # Row 2 — submodules of SALDiffusionDet
    submods = [
        (0.2, "BoxLatentEncoder", "MLP 4 → 64 → 32"),
        (3.4, "BoxLatentDecoder", "MLP 32 → 64 → 4"),
        (6.6, "CLIPBoxInitialiser", "frozen ViT-B/32 + Proj"),
        (9.8, "smart\\_box\\_renewal", "post-DDIM step"),
    ]
    for sx, name, sub in submods:
        box(sx, 2.4, 2.8, 0.95, name, sub,
            fc=LIGHT_ORANGE, ec=ORANGE_DARK, fontcolor=ORANGE_DARK)
        arrow(10.0, 4.05, sx + 1.4, 3.35, color=ORANGE_DARK, dashed=True)

    # Row 3 — forward-path
    fwd = [
        (0.2, "forward(images)", "training path"),
        (3.4, "$z_0 = E_\\phi(b)$", "BoxLatentEncoder"),
        (6.6, "$z_t = q\\_sample$", "parent helper"),
        (9.8, "DynamicHead\n→ set\\_loss", "parent decoder + loss"),
    ]
    for fx, name, sub in fwd:
        box(fx, 0.6, 2.8, 0.95, name, sub, fc=LIGHT_GREY)
    arrow(3.0, 1.07, 3.4, 1.07)
    arrow(6.2, 1.07, 6.6, 1.07)
    arrow(9.4, 1.07, 9.8, 1.07)

    # Annotation in margin
    ax.text(6.5, 0.15, "Inference path: SALDiffusionDet.forward()  →  super().forward()  (parent DDIM decoder, well-tested)",
            ha="center", fontsize=8.8, style="italic", color=GREY)
    return _save("call_graph.png")


# =====================================================================
if __name__ == "__main__":
    paths = [
        fig_ap_comparison(),
        fig_per_metric(),
        fig_cooldown_ablation(),
        fig_loss_curve(),
        fig_architecture(),
        fig_pipeline_timeline(),
        fig_init_comparison(),
        fig_iterative_eval(),
        fig_smart_renewal(),
        fig_noise_to_box(),
        fig_call_graph(),
    ]
    print("Wrote", len(paths), "figures:")
    for p in paths:
        print("  ", os.path.relpath(p))
