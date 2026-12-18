"""Generate publication-grade sleek vector diagrams for PSR-Agent:
1. fig_principle.pdf/.png   : Introduction conceptual working principle (Blind IRW Trap vs PSR-Agent)
2. fig_architecture.pdf/.png: High-end full system technical architecture flowchart
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#FFFFFF",
    ec: str = "#1B365D",
    lw: float = 1.6,
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    header_fc: str | None = None,
    title_fs: float = 8.5,
    body_fs: float = 7.2,
    rounding: float = 0.015,
    shadow: bool = True,
    zorder: int = 3,
) -> None:
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.003, y - 0.004),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor="#94A3B8",
            edgecolor="none",
            alpha=0.22,
            zorder=zorder - 1,
        )
        ax.add_patch(sh)

    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)

    if header_fc is not None:
        hh = min(h * 0.34, 0.045)
        hdr = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor=header_fc,
            edgecolor=ec,
            linewidth=lw * 0.8,
            zorder=zorder + 0.5,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hh / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color="#FFFFFF",
            zorder=zorder + 1,
        )
        if body:
            ax.text(
                x + w / 2,
                y + (h - hh) / 2,
                body,
                ha="center",
                va="center",
                fontsize=body_fs,
                color=body_color,
                linespacing=1.28,
                zorder=zorder + 1,
            )
    else:
        if body:
            ax.text(
                x + w / 2,
                y + h * 0.69,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=title_color,
                zorder=zorder + 1,
            )
            ax.text(
                x + w / 2,
                y + h * 0.31,
                body,
                ha="center",
                va="center",
                fontsize=body_fs,
                color=body_color,
                linespacing=1.25,
                zorder=zorder + 1,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_fs,
                fontweight="bold",
                color=title_color,
                zorder=zorder + 1,
            )


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.6,
    rad: float = 0.0,
    ls: str = "-",
    label: str = "",
    label_pos: tuple[float, float] | None = None,
    label_color: str | None = None,
    fs: float = 7.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.015)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.88),
            zorder=zorder + 1,
        )


def _badge(ax, x: float, y: float, text: str, fc: str, ec: str = "none", tc: str = "#FFFFFF", fs: float = 7.2) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=tc,
        bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec=ec, lw=1.0),
        zorder=7,
    )


def build_principle_diagram() -> None:
    """Fig. 1 (Introduction): Conceptual Principle of How PSR-Agent Works vs Blind IRW Trap."""
    fig, ax = plt.subplots(figsize=(13.2, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background bands
    # Top Band: Blind IRW Failure Mode
    top_band = FancyBboxPatch(
        (0.01, 0.62), 0.98, 0.35,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="#FFF5F5", edgecolor="#DC2626", linewidth=1.4, linestyle="--", zorder=1
    )
    ax.add_patch(top_band)
    _badge(ax, 0.245, 0.945, "(a) Conventional Blind Iterative Refinement (IRW-GRX): Self-Feedback Collapse", fc="#DC2626", fs=8.0)

    # Top flow boxes
    _box(ax, 0.025, 0.67, 0.17, 0.22,
         "Initial Score Map $S_0$",
         "Both True Target (Aircraft)\n& Rare Bright Roof sit in\nthe high-score upper tail",
         fc="#FFFFFF", ec="#991B1B", header_fc="#B91C1C", title_fs=8.0, body_fs=7.1)

    _box(ax, 0.235, 0.67, 0.19, 0.22,
         "Blind Tail Downweighting",
         "Score-only rule $w_i \\downarrow$\nblindly downweights BOTH\nroof false alarm & target",
         fc="#FFFFFF", ec="#991B1B", header_fc="#DC2626", title_fs=8.0, body_fs=7.1)

    _box(ax, 0.465, 0.67, 0.23, 0.22,
         "Prop. 1 Self-Amplification",
         "$\\partial s_i / \\partial \\log w_i \\leq 0$\nRoof score explodes $2.7\\times$–$7.5\\times$;\nscale stretch fakes $\\mathrm{AUC}_{(F,\\tau)}\\downarrow$",
         fc="#FEF2F2", ec="#DC2626", lw=2.0, header_fc="#991B1B", title_fs=8.0, body_fs=7.0)

    _box(ax, 0.735, 0.67, 0.24, 0.22,
         "Low-FPR Collapse (12/15 Scenes)",
         "Exploded false alarm evicts\ntrue targets from top 1% FPR\n(ABU-Beach-1: 0.493 $\\to$ 0.150)",
         fc="#FEE2E2", ec="#7F1D1D", header_fc="#7F1D1D", title_fs=8.0, body_fs=7.1)

    _arrow(ax, (0.195, 0.78), (0.235, 0.78), color="#B91C1C")
    _arrow(ax, (0.425, 0.78), (0.465, 0.78), color="#B91C1C")
    _arrow(ax, (0.695, 0.78), (0.735, 0.78), color="#B91C1C")
    # Feedback loop arrow on top
    _arrow(ax, (0.58, 0.67), (0.33, 0.67), color="#DC2626", rad=-0.22, ls="--",
           label="Unchecked Positive Feedback", label_pos=(0.455, 0.635), fs=6.8)

    # Bottom Band: PSR-Agent Working Principle
    bot_band = FancyBboxPatch(
        (0.01, 0.03), 0.98, 0.55,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="#F0F9FF", edgecolor="#0369A1", linewidth=1.6, zorder=1
    )
    ax.add_patch(bot_band)
    _badge(ax, 0.265, 0.562, "(b) Proposed PSR-Agent: How the Agent Reasons, Probes, and Safeguards Refinement", fc="#0369A1", fs=8.0)

    # 5 Sequential Steps in Bottom Band (shifted up for clean non-overlapping loops below)
    _box(ax, 0.025, 0.265, 0.155, 0.255,
         "1. Propose",
         "Rank-tail multi-scale\ncandidates $R_1\\dots R_K$\n+ secondary channel\n(preserves 1-px & weak)",
         fc="#FFFFFF", ec="#0284C7", header_fc="#0284C7", title_fs=8.2, body_fs=7.0)

    _box(ax, 0.205, 0.265, 0.175, 0.255,
         "2. Physical Evidence",
         "Material vs Gain fit:\n$c \\approx g a_r + b\\mathbf{1}$ ($\\eta_r, E^{\\mathrm{mat}}$)\n8-sector edge, 2D FFT,\nCRD check (no fake nm)",
         fc="#FFFFFF", ec="#0F766E", header_fc="#0F766E", title_fs=8.2, body_fs=7.0)

    _box(ax, 0.405, 0.265, 0.195, 0.255,
         "3. Agent Reasoning",
         "Inspects anonymous JSON\nDetects roof vs aircraft\nCalls PROBE_BACKGROUND\nif uncertain; Validator\nblocks hallucinations",
         fc="#F5F3FF", ec="#6D28D9", lw=2.0, header_fc="#6D28D9", title_fs=8.2, body_fs=7.0)

    _box(ax, 0.625, 0.265, 0.175, 0.255,
         "4. Safeguarded Update",
         "TARGET: $w \\downarrow$ (purify)\nBACKGND: paired $w \\uparrow$\nARTIFACT: freeze $w=1$\nCheck Drift ($\\delta_A, h_t$)\n& Rollback if unsafe",
         fc="#ECFDF5", ec="#059669", header_fc="#059669", title_fs=8.2, body_fs=6.9)

    _box(ax, 0.825, 0.265, 0.15, 0.255,
         "5. Certified Output",
         "Prop. 3 Rank Projection\n$\\mathrm{pAUC}(S') \\geq 0.9\\,\\mathrm{pAUC}(S_0)$\nClean low-FPR map +\nauditable trace\n(0-API SHA-256 replay)",
         fc="#FFFFFF", ec="#1E3A8A", lw=1.8, header_fc="#1E3A8A", title_fs=8.2, body_fs=6.9)

    _arrow(ax, (0.180, 0.392), (0.205, 0.392), color="#0369A1")
    _arrow(ax, (0.380, 0.392), (0.405, 0.392), color="#0F766E")
    _arrow(ax, (0.600, 0.392), (0.625, 0.392), color="#6D28D9")
    _arrow(ax, (0.800, 0.392), (0.825, 0.392), color="#059669")

    # Inner Active Probing Loop (Step 3 <-> Counterfactual Probe, cleanly above outer loop)
    _box(ax, 0.325, 0.125, 0.355, 0.095,
         "Active Counterfactual Tool: PROBE_BACKGROUND",
         "Temporary $w^{\\mathrm{probe}} = w + 0.25\\mathbf{1}_{C_R}$ tests global drift $(\\delta_A, \\delta_\\mu)$ & impact on other regions",
         fc="#EDE9FE", ec="#7C3AED", lw=1.3, title_color="#4C1D95", body_color="#4C1D95", title_fs=7.6, body_fs=6.8, shadow=False)
    _arrow(ax, (0.46, 0.265), (0.46, 0.220), color="#7C3AED", lw=1.5, label="QUERY", label_pos=(0.422, 0.242), fs=6.7)
    _arrow(ax, (0.545, 0.220), (0.545, 0.265), color="#7C3AED", lw=1.5, label="Probe Metrics", label_pos=(0.598, 0.242), fs=6.7)

    # Outer Closed-Loop Feedback (clean orthogonal route along bottom, ZERO overlap!)
    ax.plot([0.712, 0.712, 0.102], [0.265, 0.068, 0.068], color="#059669", lw=1.8, zorder=4)
    _arrow(ax, (0.102, 0.068), (0.102, 0.265), color="#059669", lw=1.8)
    ax.text(
        0.415, 0.068,
        "Accepted Outer Refinement Loop: Purified Model $(w_{t+1}, S_{t+1})$ Feeds Next Round ($t=1\\dots T$, or Rollback & Stop)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=1.1), zorder=6
    )

    _badge(ax, 0.712, 0.542, "Eliminates Collapse: 60x Lower Worst Drop", fc="#059669", fs=7.0)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig_principle.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_principle.png", bbox_inches="tight")
    plt.close(fig)


def build_architecture_diagram() -> None:
    """Fig. 2 (Method): High-End Technical Architecture Blueprint of PSR-Agent."""
    fig, ax = plt.subplots(figsize=(14.0, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top Title Banner
    banner = FancyBboxPatch(
        (0.01, 0.935), 0.98, 0.055,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#0F172A", edgecolor="#0F172A", zorder=2
    )
    ax.add_patch(banner)
    ax.text(
        0.50, 0.962,
        "PSR-Agent: Physics-Guided Agentic Reasoning & Safeguarded Iterative Background Purification Architecture",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#FFFFFF", zorder=3
    )

    # =========================================================================
    # MODULE I ZONE (Left: Blue)
    # =========================================================================
    m1 = FancyBboxPatch(
        (0.01, 0.27), 0.305, 0.64,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor="#F0F9FF", edgecolor="#0284C7", linewidth=1.6, zorder=1
    )
    ax.add_patch(m1)
    _badge(ax, 0.162, 0.892, "MODULE I: Proposal & Metadata-Aware Bridge", fc="#0284C7", fs=7.9)

    _box(ax, 0.025, 0.755, 0.275, 0.105,
         "Hyperspectral Cube $X \\in \\mathbb{R}^{H\\times W\\times B}$",
         "3 Separated Views: $X_{\\mathrm{native}}$ (preserves neg.),\n$X_{\\mathrm{robust}}$ (Med/MAD), $X_{\\mathrm{net}}$ ([0,1] neural)\nExplicit Metadata: nm-avail, radiometry, segments",
         fc="#FFFFFF", ec="#0369A1", title_fs=7.8, body_fs=6.7)

    _box(ax, 0.025, 0.575, 0.275, 0.145,
         "Multi-Scale Rank-Tail Proposer",
         "Tail transform $L_i = -\\log_{10} q_i$ (scale-invariant)\n4 Masked Gaussian scales $\\sigma \\in \\{0, 0.8, 1.6, 3.2\\}$\nHysteresis + persistence watershed + IoU/IoM merge\n25% Secondary channel ($0.01<q_0\\leq 0.10$) + Aux CRD",
         fc="#FFFFFF", ec="#0284C7", header_fc="#0369A1", title_fs=7.8, body_fs=6.6)

    _box(ax, 0.025, 0.29, 0.275, 0.25,
         "Metadata-Aware Spectral-Spatial Descriptor",
         "• Concentric rings $A_r$: $(1,4], (4,8], (8,15]$ (core-excl.)\n"
         "• Material vs Gain Decomp: $c \\approx g_r^* a_r + b_r^*\\mathbf{1}$\n"
         "   $\\Rightarrow$ Material residual $E_r^{\\mathrm{mat}}$ & ratio $\\eta_r \\in [0,1]$\n"
         "• 8-Block spectral support & 3-band impulse ratio\n"
         "• 8-Sector edge explanation & non-local repetition\n"
         "• 2D FFT axial striping + full-line bias $z$-score\n"
         "• Continuum depth $\\to$ unavailable if neg./no-nm",
         fc="#FFFFFF", ec="#0F766E", header_fc="#0F766E", title_fs=7.7, body_fs=6.45)

    _arrow(ax, (0.162, 0.755), (0.162, 0.720), color="#0369A1")
    _arrow(ax, (0.162, 0.575), (0.162, 0.540), color="#0F766E")

    # =========================================================================
    # MODULE II ZONE (Center: Indigo / Violet)
    # =========================================================================
    m2 = FancyBboxPatch(
        (0.335, 0.27), 0.315, 0.64,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor="#F5F3FF", edgecolor="#6D28D9", linewidth=1.6, zorder=1
    )
    ax.add_patch(m2)
    _badge(ax, 0.492, 0.892, "MODULE II: Active Agentic Reasoning & Replay", fc="#6D28D9", fs=7.9)

    _box(ax, 0.35, 0.76, 0.285, 0.10,
         "Anonymous Evidence Packet (Zero Leakage)",
         "Canonical JSON (R001..R016, E01..E14)\nNo scene name, no path, no GT, no semantic hints\nTagged with content hash packet_sha256",
         fc="#FFFFFF", ec="#6D28D9", title_fs=7.7, body_fs=6.6)

    # Dual Decision Engine Boxes side by side
    _box(ax, 0.35, 0.59, 0.132, 0.135,
         "Engine D (Phys)",
         "Deterministic\n3-valued logic\n(Ablation Baseline)\n0 API calls",
         fc="#FFFFFF", ec="#4F46E5", header_fc="#4F46E5", title_fs=7.5, body_fs=6.5)

    _box(ax, 0.503, 0.59, 0.132, 0.135,
         "Engine E (LLM)",
         "Isolated Codex CLI\n(gpt-6.2-sol)\nINITIAL $\\to$ REVIEW\nStrict JSON Schema",
         fc="#EDE9FE", ec="#6D28D9", lw=1.9, header_fc="#6D28D9", title_fs=7.5, body_fs=6.5)

    _box(ax, 0.35, 0.43, 0.285, 0.12,
         "Deterministic Counterfactual Probe Tool",
         "Triggered by QUERY (max 4 regions/iter)\nPROBE_BACKGROUND: $w^{\\mathrm{probe}} = w + 0.25\\mathbf{1}_{C_R}$\nReturns $\\Delta U_{\\mathrm{self}}, \\Delta U_{\\mathrm{other}}, \\delta_A, \\delta_\\mu, d_{\\max}$",
         fc="#FFFFFF", ec="#7C3AED", header_fc="#7C3AED", title_fs=7.6, body_fs=6.55)

    _box(ax, 0.35, 0.29, 0.285, 0.11,
         "Anti-Hallucination Validator & SHA-256 Cache",
         "• Verifies packet_sha256, valid evidence_refs (available=true)\n"
         "• Downgrades any hallucinated claim $\\to$ ABSTAIN\n"
         "• Atomic disk cache: record & 0-API replay_strict",
         fc="#FAF5FF", ec="#5B21B6", lw=1.7, title_color="#4C1D95", title_fs=7.5, body_fs=6.5)

    _arrow(ax, (0.300, 0.43), (0.35, 0.805), color="#4F46E5", rad=-0.12,
           label="Evidence", label_pos=(0.325, 0.65), fs=6.6)
    _arrow(ax, (0.416, 0.76), (0.416, 0.725), color="#4F46E5")
    _arrow(ax, (0.569, 0.76), (0.569, 0.725), color="#6D28D9")
    _arrow(ax, (0.535, 0.59), (0.535, 0.55), color="#7C3AED", label="QUERY", label_pos=(0.495, 0.57), fs=6.4)
    _arrow(ax, (0.595, 0.55), (0.595, 0.59), color="#7C3AED", label="REVIEW", label_pos=(0.625, 0.57), fs=6.4)
    _arrow(ax, (0.492, 0.43), (0.492, 0.40), color="#5B21B6")

    # =========================================================================
    # MODULE III ZONE (Right: Emerald / Teal)
    # =========================================================================
    m3 = FancyBboxPatch(
        (0.67, 0.27), 0.32, 0.64,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.6, zorder=1
    )
    ax.add_patch(m3)
    _badge(ax, 0.83, 0.892, "MODULE III: Safeguarded Purification & Certificates", fc="#059669", fs=7.9)

    _box(ax, 0.685, 0.74, 0.29, 0.12,
         "Damped Budgeted Weight Controller",
         "$w^{\\mathrm{trial}} = \\mathrm{clip}((1-\\gamma)w_t + \\gamma\\hat{w}, w_{\\min}, w_{\\max})$\n"
         "Backtrack $\\gamma \\in \\{0.5, 0.25, 0.125\\}$; ARTIFACT frozen at $1$\n"
         "Budgets: $M_-\\leq 0.015$, $M_+\\leq 0.008$, $N_{\\mathrm{eff}}\\geq 0.96N$",
         fc="#FFFFFF", ec="#059669", header_fc="#059669", title_fs=7.6, body_fs=6.5)

    _box(ax, 0.685, 0.58, 0.29, 0.13,
         "Pluggable Detector Refit (Shadow Models $S_C, S_B$)",
         "• GRX: $\\Sigma=(1-\\rho)C(w)+\\rho T_0$ (FP64 Cholesky)\n"
         "• CRD: $\\Gamma_i = \\mathrm{diag}((d_{ij}^2+\\delta)/w_j)$ (GPU FP64)\n"
         "• Auto-AD: $w_i a_i \\ell(e_i)$ + verified-BG override\n"
         "• RGAE: $w_i \\ell_{2,1}(e_i)$ + dynamic graph $A_{ij}\\sqrt{w_iw_j}$",
         fc="#FFFFFF", ec="#047857", header_fc="#047857", title_fs=7.5, body_fs=6.45)

    _box(ax, 0.685, 0.395, 0.29, 0.155,
         "4-Layer Validation Gate & Rollback",
         "Gate 1 (Prop. 2 Drift): $\\delta_A \\leq 0.25,\\ h_t \\leq 0.10$\n"
         "Gate 2 (Utility): $\\Delta J(S) \\geq 0.001$, bound $\\mathcal{H}/\\mathcal{F}/\\mathcal{U}$\n"
         "Gate 3 (Paired Counterfactual): accept $S_B$ iff $S_B \\succ S_C$\n"
         "Fail all $\\gamma$ $\\Rightarrow$ Rollback $(w_t, S_t)$ & Terminate",
         fc="#D1FAE5", ec="#065F46", lw=1.9, header_fc="#065F46", title_fs=7.6, body_fs=6.5)

    _box(ax, 0.685, 0.29, 0.29, 0.08,
         "Gate 4: Prop. 3 Certified Rank Projection",
         "$O(K\\log K)$ projection: $\\mathrm{pAUC}_\\beta(S') \\geq \\mathrm{pAUC}_\\beta(S_0) - d/(\\beta M)$\nOutputs: Raw, CertExp, and CertStrict ($\\geq 90\\%$ retention)",
         fc="#EFF6FF", ec="#1D4ED8", lw=1.7, title_color="#1E3A8A", body_color="#1E3A8A", title_fs=7.5, body_fs=6.45)

    _arrow(ax, (0.635, 0.345), (0.685, 0.80), color="#059669", rad=-0.10,
           label="Validated\nActions", label_pos=(0.66, 0.60), fs=6.4)
    _arrow(ax, (0.83, 0.74), (0.83, 0.71), color="#047857")
    _arrow(ax, (0.83, 0.58), (0.83, 0.55), color="#065F46")
    _arrow(ax, (0.83, 0.395), (0.83, 0.37), color="#1D4ED8", label="Converged", label_pos=(0.885, 0.382), fs=6.3)

    # Outer refinement feedback arrow (Gate 1-3 Accepted -> Module I Proposal for next iteration)
    ax.plot([0.685, 0.66, 0.66, 0.162], [0.47, 0.47, 0.225, 0.225], color="#059669", lw=1.8, zorder=4)
    _arrow(ax, (0.162, 0.225), (0.162, 0.29), color="#059669", lw=1.8)
    ax.text(
        0.42, 0.225,
        "Accepted Outer Refinement Loop: Feed Updated $(w_{t+1}, S_{t+1})$ Back to Multi-Scale Proposal ($t \\leftarrow t+1,\\ T_{\\max}=3$)",
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=1.1), zorder=6
    )

    # =========================================================================
    # BOTTOM SECURITY FIREWALL: STRICT OFFLINE EVALUATION (ZERO GT LEAKAGE)
    # =========================================================================
    ax.plot([0.01, 0.99], [0.165, 0.165], color="#DC2626", lw=1.5, ls="--", zorder=4)
    _badge(ax, 0.50, 0.165, "STRICT DATA-LEAKAGE FIREWALL  (Ground Truth NEVER Accessible to Modules I–III)", fc="#DC2626", fs=7.3)

    eval_band = FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.12,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.4, zorder=1
    )
    ax.add_patch(eval_band)

    _box(ax, 0.03, 0.035, 0.29, 0.09,
         "Isolated Offline GT & Manifest",
         "SHA-256 verified cubes + separated GT loader\n15 scenes (ABU-13, HYDICE, San Diego)",
         fc="#FFFFFF", ec="#475569", title_fs=7.6, body_fs=6.6, shadow=False)

    _box(ax, 0.355, 0.035, 0.31, 0.09,
         "Scale-Invariant & 3D-ROC Suite",
         "Frozen linear min-max; exact step 3D-ROC;\nPrimary: $\\mathrm{pAUC}_{0.01}$, $P_D@10^{-2}$, AUPR, $R_{\\mathrm{new}}$",
         fc="#FFFFFF", ec="#475569", title_fs=7.6, body_fs=6.6, shadow=False)

    _box(ax, 0.70, 0.035, 0.27, 0.09,
         "Statistical & Safety Audit",
         "10,000 paired bootstrap 95% CIs, Wilcoxon test,\nRQ4 10%–40% corruption & 0-API replay check",
         fc="#FFFFFF", ec="#475569", title_fs=7.6, body_fs=6.6, shadow=False)

    _arrow(ax, (0.83, 0.29), (0.83, 0.125), color="#1D4ED8", lw=1.6, ls=":")
    _arrow(ax, (0.32, 0.08), (0.355, 0.08), color="#475569")
    _arrow(ax, (0.665, 0.08), (0.70, 0.08), color="#475569")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_architecture.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_principle_diagram()
    build_architecture_diagram()
    print("Generated fig_principle and fig_architecture (PDF + 300-DPI PNG) successfully!")

