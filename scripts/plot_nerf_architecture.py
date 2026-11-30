"""Generate a clean diagram of the NeRF MLP architecture (src/model.py)."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, text, fc="#eef4ff", ec="#2b579a", lw=1.4, fontsize=9, bold=False):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#111111",
    )


def arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.3, rad=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        ),
    )


def main():
    out_dir = Path(__file__).resolve().parent.parent / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nerf_mlp_architecture.png"

    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=220)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    # Title
    ax.text(
        6.1,
        4.52,
        "NeRF Coordinate MLP Architecture (Mildenhall et al., 2020 / src/model.py)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
    )

    # Row 1 (y = 3.2): Positional input & 8-layer coordinate backbone
    y_main = 3.15
    draw_box(ax, 0.85, y_main, 1.35, 0.82, "3D Position\n" + r"$\mathbf{x}=(x,y,z)\in\mathbb{R}^3$", fc="#f5f5f5", ec="#555555", fontsize=8.5)
    draw_box(ax, 2.65, y_main, 1.55, 0.92, "Positional Enc.\n" + r"$\gamma(\mathbf{x})\in\mathbb{R}^{63}$" + "\n" + r"($L=10$ / FFT $\omega_i$)", fc="#fff4e5", ec="#c55a11", fontsize=8.3, bold=True)
    arrow(ax, 1.56, y_main, 1.84, y_main)

    # Layers 0..3
    draw_box(ax, 4.45, y_main, 1.35, 0.82, "Layers 0–3\n4x FC (256)\n+ ReLU", fc="#e8f1fa", ec="#2b579a", fontsize=8.5)
    arrow(ax, 3.46, y_main, 3.74, y_main)

    # Layer 4 (skip concat)
    draw_box(ax, 6.20, y_main, 1.45, 0.90, "Layer 4 + Skip\nConcat [256, 63]\n" + r"$\rightarrow$ FC 256 + ReLU", fc="#e3f6e8", ec="#217346", fontsize=8.2, bold=True)
    arrow(ax, 5.16, y_main, 5.44, y_main)

    # Skip arrow from gamma(x) over top of Layers 0-3 into Layer 4
    ax.annotate(
        "",
        xy=(6.20, y_main + 0.49),
        xytext=(2.65, y_main + 0.50),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#c55a11",
            lw=1.3,
            linestyle="--",
            connectionstyle="bar,fraction=-0.16",
        ),
    )
    ax.text(4.45, 4.02, r"Skip connection: $\gamma(\mathbf{x})$ (dim 63)", ha="center", va="center", fontsize=8, color="#c55a11")

    # Layers 5..7
    draw_box(ax, 7.95, y_main, 1.35, 0.82, "Layers 5–7\n3x FC (256)\n+ ReLU", fc="#e8f1fa", ec="#2b579a", fontsize=8.5)
    arrow(ax, 6.96, y_main, 7.24, y_main)

    # Density branch (top right)
    draw_box(ax, 9.95, 3.75, 1.75, 0.62, "Density Head\n" + r"FC(256$\rightarrow$1) $\rightarrow\sigma$", fc="#fde8e8", ec="#b42318", fontsize=8.4, bold=True)
    arrow(ax, 8.66, y_main + 0.15, 9.04, 3.75)

    # Feature linear (middle)
    draw_box(ax, 9.75, 2.50, 1.45, 0.68, "Feature Linear\n" + r"FC(256$\rightarrow$256)", fc="#e8f1fa", ec="#2b579a", fontsize=8.4)
    arrow(ax, 8.66, y_main - 0.15, 8.99, 2.50)

    # Row 2 (y = 1.05): Viewing direction & RGB head
    y_view = 1.05
    draw_box(ax, 2.65, y_view, 1.55, 0.78, "View Direction\n" + r"$\mathbf{d}=(\theta,\phi)\in\mathbb{R}^3$", fc="#f5f5f5", ec="#555555", fontsize=8.5)
    draw_box(ax, 4.75, y_view, 1.65, 0.84, "Dir. Encoding\n" + r"$\gamma(\mathbf{d})\in\mathbb{R}^{27}$" + "\n" + r"($L=4$)", fc="#fff4e5", ec="#c55a11", fontsize=8.3, bold=True)
    arrow(ax, 3.46, y_view, 3.89, y_view)

    draw_box(ax, 7.35, y_view, 1.85, 0.84, "View Concat + FC\n[256, 27] = 283\n" + r"$\rightarrow$ FC 128 + ReLU", fc="#f3e8ff", ec="#6b21a8", fontsize=8.2)
    arrow(ax, 5.61, y_view, 6.39, y_view)
    arrow(ax, 9.75, 2.12, 8.31, y_view + 0.20, rad=-0.12)

    draw_box(ax, 10.25, y_view, 1.85, 0.80, "RGB Output\n" + r"FC(128$\rightarrow$3) + $\sigma_{\mathrm{sig}}$" + "\n" + r"$\mathbf{c}=(r,g,b)\in[0,1]^3$", fc="#fde8e8", ec="#b42318", fontsize=8.3, bold=True)
    arrow(ax, 8.31, y_view, 9.29, y_view)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved diagram to {out_path}")


if __name__ == "__main__":
    main()
