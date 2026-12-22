"""Generate a block with seeded spherical pores and its true mask.

The block fills the volume, so every voxel under the threshold is a pore and a
threshold on the grey values equals the mask voxel for voxel. Files written:
``block.nrrd`` (uint16 grey values, x y z), ``mask.nrrd`` (uint8, 1 in a pore)
and ``truth.json`` (the pores, the counts and a threshold between the two
grey levels).

    python make_block.py --size 256 --seed 7 --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nrrd
import numpy as np

MATERIAL, VOID, NOISE = 40000, 8000, 1500


def make(
    size: int, seed: int, spacing: float, pores: int
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    mask = np.zeros((size, size, size), dtype=np.uint8)
    listed = []
    grid = np.arange(size, dtype=np.float32)
    for _ in range(pores):
        radius = float(rng.uniform(size * 0.012, size * 0.045))
        centre = rng.uniform(radius + 2, size - radius - 2, size=3)
        lo = np.maximum(0, np.floor(centre - radius - 1).astype(int))
        hi = np.minimum(size, np.ceil(centre + radius + 2).astype(int))
        x = grid[lo[0] : hi[0], None, None] - centre[0]
        y = grid[None, lo[1] : hi[1], None] - centre[1]
        z = grid[None, None, lo[2] : hi[2]] - centre[2]
        mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] |= (
            x * x + y * y + z * z <= radius * radius
        )
        listed.append({"centre_voxels": [float(c) for c in centre], "radius_voxels": radius})
    grey = np.where(mask == 1, VOID, MATERIAL).astype(np.float32)
    grey += rng.normal(0, NOISE, size=grey.shape).astype(np.float32)
    return np.clip(grey, 0, 65535).astype(np.uint16), mask, listed


def write(out: Path, size: int, seed: int, spacing: float = 0.02, pores: int | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pores = pores if pores is not None else max(8, size // 8)
    grey, mask, listed = make(size, seed, spacing, pores)
    header = {
        "space dimension": 3,
        "space directions": np.eye(3) * spacing,
        "space origin": np.zeros(3),
        "space units": ["mm", "mm", "mm"],
        "encoding": "raw",
    }
    nrrd.write(str(out / "block.nrrd"), grey, header)
    nrrd.write(str(out / "mask.nrrd"), mask, {**header, "segments": json.dumps({"1": "void"})})
    truth = {
        "size": size,
        "seed": seed,
        "spacing_mm": spacing,
        "threshold": (MATERIAL + VOID) // 2,
        "void_voxels": int(mask.sum()),
        "void_fraction": float(mask.mean()),
        "pores": listed,
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--spacing", type=float, default=0.02)
    parser.add_argument("--pores", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    made = write(args.out, args.size, args.seed, args.spacing, args.pores)
    print(json.dumps({k: v for k, v in made.items() if k != "pores"}))
