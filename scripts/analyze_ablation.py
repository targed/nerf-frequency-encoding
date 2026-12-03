"""Analyze 3-way NeRF frequency encoding ablation and generate paper figures."""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

from src.frequency_analysis import compute_radial_frequencies, compute_scene_frequencies
from src.load_blender import load_blender_data


REPO_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = REPO_ROOT / "logs"
FIG_DIR = REPO_ROOT.parent / "CS5404_Final_Project_Report" / "figures"

RUNS = [
    ("ablation_dyadic", "Dyadic Baseline ($2^k$)", "#1f77b4", "-o"),
    ("ablation_fft_scaled", "Empirical FFT (Scaled [1, 512])", "#d95f02", "-s"),
    ("ablation_fft_unscaled", "Empirical FFT (Unscaled Radii)", "#1b9e77", "--^"),
]


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def paired_stats(cand: List[float], base: List[float]) -> Dict[str, float]:
    c = np.asarray(cand, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    diff = c - b
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std_diff / np.sqrt(n) if n > 0 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_stat, t_pval = stats.ttest_rel(c, b) if n > 1 else (0.0, 1.0)
    try:
        _, w_pval = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
    except ValueError:
        w_pval = 1.0
    return {
        "n": int(n),
        "cand_mean": float(np.mean(c)),
        "cand_std": float(np.std(c, ddof=1)),
        "base_mean": float(np.mean(b)),
        "base_std": float(np.std(b, ddof=1)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_low": mean_diff - t_crit * se,
        "ci95_high": mean_diff + t_crit * se,
        "t_stat": float(t_stat),
        "t_pvalue": float(t_pval),
        "wilcoxon_pvalue": float(w_pval),
    }


def make_dataset_and_spectrum_figures() -> Dict[str, List[float]]:
    images, _, _, _, i_split = load_blender_data(
        str(REPO_ROOT / "data" / "nerf_synthetic" / "lego"), half_res=True, testskip=8
    )
    images_w = images[..., :3] * images[..., 3:] + (1.0 - images[..., 3:])
    train_imgs = images_w[i_split[0]]

    # 1. Lego dataset example views
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.1), dpi=220)
    for ax, idx in zip(axes, [0, 33, 66]):
        ax.imshow(np.clip(train_imgs[idx], 0.0, 1.0))
        ax.set_title(f"Train View #{idx}", fontsize=9.5)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lego_dataset_example.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Radial spectrum + carrier comparison
    tr_t = torch.as_tensor(train_imgs, dtype=torch.float32)
    radii, profile = compute_radial_frequencies(tr_t, num_freqs=10)
    radii_nz = radii[1:]
    profile_nz = profile[1:]

    dyadic = compute_scene_frequencies(tr_t, num_freqs=10, method="dyadic").numpy()
    scaled = compute_scene_frequencies(tr_t, num_freqs=10, method="fft_empirical").numpy()
    unscaled = compute_scene_frequencies(tr_t, num_freqs=10, method="fft_unscaled").numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.2), dpi=220)
    ax1.loglog(radii_nz, profile_nz, color="#4a148c", linewidth=1.6, label="Lego Mean Radial FFT $|F(r)|$")
    # Reference 1/f slope anchored at r=2
    ref_line = profile_nz[1] * (radii_nz[1] / radii_nz)
    ax1.loglog(radii_nz, ref_line, "--", color="#666666", linewidth=1.2, label=r"Reference $1/f$ natural-image decay ($1/f^2$ power)")
    ax1.set_title("Blender Lego (400x400) Mean Radial FFT Magnitude Spectrum", fontsize=10.5)
    ax1.set_xlabel("Radial Frequency $r$ (cycles / image)", fontsize=9.5)
    ax1.set_ylabel("Mean Magnitude (log scale)", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.5)

    idx_k = np.arange(10)
    ax2.plot(idx_k, dyadic, "-o", color="#1f77b4", markersize=5, label=r"Dyadic Baseline ($2^k$)")
    ax2.plot(idx_k, scaled, "-s", color="#d95f02", markersize=5, label="Empirical FFT (Scaled [1, 512])")
    ax2.plot(idx_k, unscaled, "--^", color="#1b9e77", markersize=5, label="Empirical FFT (Unscaled Radii)")
    ax2.set_yscale("log", base=2)
    ax2.set_xticks(idx_k)
    ax2.set_title("Selected Positional Encoding Carrier Frequencies ($L=10$)", fontsize=10.5)
    ax2.set_xlabel("Frequency Band Index $k$", fontsize=9.5)
    ax2.set_ylabel("Carrier Scale $\\omega_k$ (log$_2$ scale)", fontsize=9.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "lego_frequency_spectrum.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "dyadic": dyadic.tolist(),
        "fft_scaled": scaled.tolist(),
        "fft_unscaled": unscaled.tolist(),
    }


def make_convergence_figure(histories: Dict[str, Dict]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)
    for key, label, color, style in RUNS:
        h = histories[key]
        val_steps = [e["step"] for e in h["val"]]
        val_psnrs = [e["val_psnr"] for e in h["val"]]
        tr_steps = [e["step"] for e in h["train"]]
        tr_losses = [e["loss"] for e in h["train"]]
        ax1.plot(val_steps, val_psnrs, style, color=color, markersize=3.5, linewidth=1.6, label=label)
        ax2.plot(tr_steps, tr_losses, style, color=color, markersize=3.5, linewidth=1.6, label=label)

    ax1.set_title("Validation PSNR vs. Iteration (Lego 400x400)", fontsize=10)
    ax1.set_xlabel("Training Iteration", fontsize=9.5)
    ax1.set_ylabel("Validation PSNR (dB)", fontsize=9.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Training MSE Loss vs. Iteration", fontsize=10)
    ax2.set_xlabel("Training Iteration", fontsize=9.5)
    ax2.set_ylabel("Total Ray MSE Loss (log scale)", fontsize=9.5)
    ax2.set_yscale("log")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_convergence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_rendered_comparison_figure(view_idx: int = 8) -> None:
    gt_path = LOGS_DIR / "ablation_dyadic" / "eval_test" / f"test_{view_idx:03d}_gt.png"
    gt = imageio.imread(gt_path).astype(np.float32) / 255.0

    preds = {}
    for key, _, _, _ in RUNS:
        p = LOGS_DIR / key / "eval_test" / f"test_{view_idx:03d}_pred.png"
        preds[key] = imageio.imread(p).astype(np.float32) / 255.0

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 5.8), dpi=220)
    titles = [
        ("Ground Truth", gt, None),
        ("Dyadic ($2^k$)", preds["ablation_dyadic"], np.abs(preds["ablation_dyadic"] - gt).mean(axis=-1)),
        ("Empirical Scaled [1,512]", preds["ablation_fft_scaled"], np.abs(preds["ablation_fft_scaled"] - gt).mean(axis=-1)),
        ("Empirical Unscaled", preds["ablation_fft_unscaled"], np.abs(preds["ablation_fft_unscaled"] - gt).mean(axis=-1)),
    ]

    for col, (title, img, err) in enumerate(titles):
        axes[0, col].imshow(img)
        axes[0, col].set_title(title, fontsize=9.5)
        axes[0, col].axis("off")
        if err is None:
            axes[1, col].axis("off")
            axes[1, col].text(0.5, 0.5, "Reference Target\n(Error = 0)", ha="center", va="center", fontsize=9, color="#444444")
        else:
            axes[1, col].imshow(np.clip(err, 0.0, 0.25), cmap="inferno", vmin=0.0, vmax=0.25)
            axes[1, col].set_title(f"Mean Abs Error (MAE={err.mean():.4f})", fontsize=8.5)
            axes[1, col].axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "rendered_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    carriers = make_dataset_and_spectrum_figures()

    histories = {key: load_json(LOGS_DIR / key / "history.json") for key, _, _, _ in RUNS}
    metrics = {key: load_json(LOGS_DIR / key / "eval_test" / "metrics.json") for key, _, _, _ in RUNS}

    make_convergence_figure(histories)
    make_rendered_comparison_figure(view_idx=8)

    summary: Dict = {"carriers": carriers, "runs": {}, "paired_vs_dyadic": {}}
    for key, _, _, _ in RUNS:
        m = metrics[key]
        h = histories[key]
        psnrs = [x["psnr"] for x in m["per_image"]]
        ssims = [x["ssim"] for x in m["per_image"]]
        lpipss = [x["lpips"] for x in m["per_image"]]
        summary["runs"][key] = {
            "mean_psnr": float(np.mean(psnrs)),
            "std_psnr": float(np.std(psnrs, ddof=1)),
            "mean_ssim": float(np.mean(ssims)),
            "std_ssim": float(np.std(ssims, ddof=1)),
            "mean_lpips": float(np.mean(lpipss)),
            "std_lpips": float(np.std(lpipss, ddof=1)),
            "train_time_s": float(h["train"][-1]["elapsed_s"]),
            "final_val_psnr": float(h["val"][-1]["val_psnr"]),
        }

    base_m = metrics["ablation_dyadic"]["per_image"]
    for cand_key in ("ablation_fft_scaled", "ablation_fft_unscaled"):
        cand_m = metrics[cand_key]["per_image"]
        summary["paired_vs_dyadic"][cand_key] = {
            "psnr": paired_stats([x["psnr"] for x in cand_m], [x["psnr"] for x in base_m]),
            "ssim": paired_stats([x["ssim"] for x in cand_m], [x["ssim"] for x in base_m]),
            "lpips": paired_stats([x["lpips"] for x in cand_m], [x["lpips"] for x in base_m]),
        }

    out_json = LOGS_DIR / "ablation_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
