"""Figure of the seven training augmentations applied to one image of the dataset.

Each panel applies one of the article's single-op augmentations (data_utils.build_article_augmentation,
the ops used in training) with one parameter value drawn from its training range, shown in the title.
The street figure uses one 90-degree Street View tile (the unit the model augments); the aerial figure
uses the orthophoto patch of the same point. Geometric ops fill with white, as in training.

Usage:
    python tools/plot_augmentation_examples.py                      # P007033, street + aerial
    python tools/plot_augmentation_examples.py --point P006499 --seed 3 --tile 1
"""

import argparse
import glob
import os
import random
import sys

import albumentations as A
import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import WHITE, _AddToBrightness, _LinearContrast, split_tiles  # noqa: E402


def draw_ops(rng):
    """(title, transform) per op: one value from each training range, applied as a fixed value."""
    geo = dict(fill=WHITE, border_mode=cv2.BORDER_CONSTANT, p=1.0)
    b = rng.randint(-30, 30)
    a = rng.uniform(0.5, 2.0)
    sx, sy = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)
    lam = rng.uniform(0.01, 0.15)
    rot = rng.uniform(-25, 25)
    tx, ty = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
    hx, hy = rng.uniform(-15, 15), rng.uniform(-15, 15)
    return [
        (f"brightness Δ={b:+d}", _AddToBrightness(add=(b, b))),
        (f"contrast α={a:.2f}", _LinearContrast(alpha=(a, a))),
        (f"scale x={sx:.2f}, y={sy:.2f}",
         A.Affine(scale={"x": (sx, sx), "y": (sy, sy)}, keep_ratio=False, **geo)),
        (f"perspective λ={lam:.3f}", A.Perspective(scale=(lam, lam), keep_size=True, fit_output=False, **geo)),
        (f"rotation θ={rot:+.1f}°", A.Affine(rotate=(rot, rot), **geo)),
        (f"translation x={tx:+.2f}, y={ty:+.2f}",
         A.Affine(translate_percent={"x": (tx, tx), "y": (ty, ty)}, **geo)),
        (f"shear x={hx:+.1f}°, y={hy:+.1f}°", A.Affine(shear={"x": (hx, hx), "y": (hy, hy)}, **geo)),
    ]


def grid(img, ops, seed, out_base):
    """Original + one panel per op, 3 columns; saved as PNG and PDF."""
    panels = [("original", img)] + [(t, A.Compose([op], seed=seed)(image=img)["image"]) for t, op in ops]
    cols = 3
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.45 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{out_base}.png / .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", default="P007033")
    ap.add_argument("--image", default="front", choices=["front", "back"], help="Street View image of the point")
    ap.add_argument("--tile", type=int, default=0, choices=[0, 1], help="left (0) or right (1) 90-degree tile")
    ap.add_argument("--view", default="both", choices=["street", "aerial", "both"])
    ap.add_argument("--seed", type=int, default=46, help="draws the parameter values")
    ap.add_argument("--street-dir", default=os.path.join("views_output", "streetview", "images"))
    ap.add_argument("--aerial-dir", default=os.path.join("views_output", "wms_patches", "images"))
    ap.add_argument("--out-dir", default=os.path.join("results", "augmentation_examples"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    ops = draw_ops(rng)  # same values for street and aerial
    if args.view in ("street", "both"):
        img = np.asarray(Image.open(os.path.join(args.street_dir, f"{args.point}_{args.image}.png")).convert("RGB"))
        tile = np.ascontiguousarray(split_tiles(img)[args.tile])
        grid(tile, ops, args.seed, os.path.join(args.out_dir, f"augmentations_street_{args.point}"))
    if args.view in ("aerial", "both"):
        path = glob.glob(os.path.join(args.aerial_dir, f"{args.point}_lat*.png"))[0]
        img = np.asarray(Image.open(path).convert("RGB"))
        grid(img, ops, args.seed, os.path.join(args.out_dir, f"augmentations_aerial_{args.point}"))


if __name__ == "__main__":
    main()
