"""Generate tiny synthetic test dataset for NeRF CI and rapid sanity checks."""

import json
import os
import imageio.v2 as imageio
import numpy as np


def generate_tiny_lego(output_dir: str = "data/tiny_lego") -> None:
    """Generate 4 tiny 32x32 test frames and transform JSONs."""
    os.makedirs(output_dir, exist_ok=True)
    frames = []
    for i in range(4):
        img = np.zeros((32, 32, 4), dtype=np.uint8)
        img[8:24, 8:24] = [200 + i * 10, 50, 50, 255]
        img_path = os.path.join(output_dir, f"r_{i}.png")
        imageio.imwrite(img_path, img)
        matrix = np.eye(4).tolist()
        matrix[2][3] = 4.0
        frames.append({"file_path": f"./r_{i}", "transform_matrix": matrix})

    meta = {"camera_angle_x": 0.691111, "frames": frames}
    for s in ["train", "val", "test"]:
        out_json = os.path.join(output_dir, f"transforms_{s}.json")
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2)

    print(f"Tiny Lego dataset successfully generated at {output_dir}")


if __name__ == "__main__":
    generate_tiny_lego()
