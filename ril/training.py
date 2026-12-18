"""Streaming online k-means for local CSV files."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def cuda_backend():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        cp.zeros(1).sum().item()
        return cp
    except Exception:
        return None


def gpu_status():
    cp = cuda_backend()
    if cp is None:
        return "CUDA unavailable; CPU is available"
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


def batches(path, features, batch_size):
    for frame in pd.read_csv(path, usecols=features, chunksize=batch_size, encoding="utf-8-sig"):
        values = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        values = values[np.isfinite(values).all(axis=1)]
        if len(values):
            yield values


def train(path, features, k=3, batch_size=8192, device="auto", seed=42):
    if len(features) < 2 or len(set(features)) != len(features):
        raise ValueError("Choose at least two distinct numeric features.")
    if k < 2 or batch_size < k:
        raise ValueError("Batch size must be at least the number of clusters.")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("Device must be auto, cpu or cuda.")
    n = 0
    mean = np.zeros(len(features))
    m2 = np.zeros(len(features))
    for x in batches(path, features, batch_size):
        delta = x.mean(axis=0) - mean
        total = n + len(x)
        m2 += ((x - x.mean(axis=0)) ** 2).sum(axis=0) + delta**2 * n * len(x) / total
        mean += delta * len(x) / total
        n = total
    if n < k:
        raise ValueError("Not enough complete finite rows.")
    scale = np.sqrt(m2 / n)
    scale[scale == 0] = 1
    # Small clustering problems often spend most time parsing CSV and
    # transferring batches. Prefer CPU for these in auto mode.
    try_gpu = device == "cuda" or (device == "auto" and k * len(features) > 128)
    cp = cuda_backend() if try_gpu else None
    use_cuda = cp is not None
    if device == "cuda" and not use_cuda:
        raise ValueError("CUDA requires a working CuPy installation and NVIDIA driver.")
    rng = np.random.default_rng(seed)
    centers = None
    counts = np.zeros(k)
    for x in batches(path, features, batch_size):
        x = ((x - mean) / scale).astype(np.float32)
        if centers is None:
            if len(x) < k:
                continue
            centers = x[rng.choice(len(x), k, replace=False)].copy()
            if use_cuda:
                centers = cp.asarray(centers)
                counts = cp.zeros(k, dtype=cp.float64)
        if use_cuda:
            t = cp.asarray(x)
            labels = (cp.sum(centers**2, axis=1) - 2 * t @ centers.T).argmin(axis=1)
            sums = cp.zeros_like(centers)
            cp.add.at(sums, labels, t)
            hits = cp.bincount(labels, minlength=k)
            total = counts + hits
            centers = cp.where(total[:, None] > 0,
                (centers * counts[:, None] + sums) / cp.maximum(total[:, None], 1), centers).astype(cp.float32)
            counts = total
        else:
            labels = (np.sum(centers**2, axis=1) - 2 * x @ centers.T).argmin(axis=1)
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, x)
            hits = np.bincount(labels, minlength=k)
            total = counts + hits
            centers = np.where(total[:, None] > 0,
                (centers * counts[:, None] + sums) / np.maximum(total[:, None], 1), centers)
            counts = total
    if centers is None:
        raise ValueError("First usable batch needs at least k complete rows.")
    if use_cuda:
        centers, counts = cp.asnumpy(centers), cp.asnumpy(counts)
    return {"algorithm": "online-kmeans", "features": features, "mean": mean.tolist(),
            "scale": scale.tolist(), "centers": centers.tolist(), "counts": counts.tolist(),
            "rows_available": n, "device": "cuda" if use_cuda else "cpu",
            "batch_size": batch_size, "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", default="ril_model.json")
    args = parser.parse_args()
    model = train(args.csv, args.features, args.clusters, args.batch_size, args.device)
    with Path(args.output).open("x", encoding="utf-8") as f:
        json.dump(model, f, indent=2)
    print("Saved", args.output, "using", model["device"])


if __name__ == "__main__":
    main()
