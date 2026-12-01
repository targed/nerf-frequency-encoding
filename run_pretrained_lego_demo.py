"""Render a novel view using bmild/nerf's official run_nerf.py and pre-trained lego_example weights."""

import os
import time
import numpy as np
import tensorflow as tf
import run_nerf

tf.compat.v1.enable_eager_execution()

data = np.load("tiny_nerf_data.npz")
testimg = data["images"][101]
testpose = data["poses"][101]
focal = float(data["focal"])
H, W = testimg.shape[:2]

config = os.path.join("logs", "lego_example", "config.txt")
ft_path = os.path.join("logs", "lego_example", "model_200000.npy")

parser = run_nerf.config_parser()
args = parser.parse_args("--config {} --ft_path {}".format(config, ft_path))
args.white_bkgd = False  # Match black background of tiny_nerf_data.npz for PSNR

_, render_kwargs_test, start, _, _ = run_nerf.create_nerf(args)
render_kwargs_test.update({"near": 2.0, "far": 6.0})

t0 = time.time()
rgb, disp, acc, _ = run_nerf.render(
    H, W, focal, chunk=1024 * 16, c2w=testpose[:3, :4], **render_kwargs_test
)
elapsed_100 = time.time() - t0

rgb_np = np.clip(rgb.numpy(), 0.0, 1.0)
disp_np = disp.numpy()
mse = float(np.mean((rgb_np - testimg) ** 2))
psnr = -10.0 * np.log10(mse)

print(
    "Rendered 100x100 holdout view from step %d in %.2f s | PSNR=%.2f dB"
    % (start, elapsed_100, psnr)
)

# Also render a higher-res 200x200 view for visual clarity
t1 = time.time()
rgb_hi, disp_hi, acc_hi, _ = run_nerf.render(
    H * 2, W * 2, focal * 2.0, chunk=1024 * 16, c2w=testpose[:3, :4], **render_kwargs_test
)
elapsed_200 = time.time() - t1
print("Rendered 200x200 view in %.2f s" % elapsed_200)

np.savez(
    "lego_demo_results.npz",
    testimg=np.clip(testimg, 0.0, 1.0),
    rgb_100=rgb_np,
    disp_100=disp_np,
    rgb_200=np.clip(rgb_hi.numpy(), 0.0, 1.0),
    disp_200=disp_hi.numpy(),
    psnr=np.array(psnr),
    elapsed_100=np.array(elapsed_100),
    elapsed_200=np.array(elapsed_200),
    tf_version=np.array(tf.__version__),
    step=np.array(start),
)
print("Saved lego_demo_results.npz")
