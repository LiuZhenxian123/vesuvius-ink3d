"""Evaluate the frozen public weights at distant mixed-class blocks on the training scan.
No classifier fitting, text rendering or cross-scroll claims.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score, average_precision_score
from collect import load, rank, verify, fetch, file, root
from volume import predict

HERE = Path(__file__).resolve().parent
VOLUME_SHA = "eb38750c18fe492e108064d80499cab72071f31478b04d9c46e894fe3f468ee4"
WEIGHTS_SHA = "a835ba731b16061a4c9db0fb428c7a8e6419aaf6c8df2c077ab2a707f68cde1e"
DIGEST_LIST_SHA = "1320a5e6421be594bb872603476659d47cc386f0512e5e1caeeeebf4fbe1b7d0"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def select():
    rows = load()
    train = rank(rows)
    assert len(train) == 20
    verify(train)
    groups = {}
    for k, rr in sorted(rows.items()):
        if min(max(abs(a - b) for a, b in zip(k, t)) for t in train) < 3:
            continue
        tags = {}
        for z, y, x, v, _ in rr:
            tags.setdefault((z, y, x), set()).add(v)
        loc = np.array(
            [(*p, next(iter(s))) for p, s in sorted(tags.items()) if len(s) == 1],
            dtype=int,
        )
        if len(loc) > 1 and len(np.unique(loc[:, 3])) == 2:
            groups[k] = loc
    assert set(groups).isdisjoint(train)
    return groups


def get_path(k):
    if not fetch(k):
        raise OSError("Missing holdout block. Retry to resume from the data cache.")
    return file(k)


def test():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("holdout-check.json"))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output file")
    os.umask(0o077)
    (root / "data").mkdir(parents=True, exist_ok=True)
    weightfile = HERE / "results/weights.npz"
    if (
        digest(weightfile.read_bytes()) != WEIGHTS_SHA
        or digest((HERE / "volume.py").read_bytes()) != VOLUME_SHA
    ):
        raise ValueError("Use the original released volume.py and weights.npz")
    with np.load(weightfile, allow_pickle=False) as params:
        weights = {k: params[k].copy() for k in ("bias", "coef")}
    points = select()
    assert len(points) == 160 and sum(map(len, points.values())) == 524
    print(
        "planned blocks",
        len(points),
        "labeled voxels",
        sum(map(len, points.values())),
        flush=True,
    )
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for k, path in zip(points, pool.map(get_path, points)):
            b = path.read_bytes()
            cube = np.frombuffer(b, dtype="u1").reshape((128,) * 3)
            loc = points[k]
            idx = tuple(loc[:, :3].T)
            y = loc[:, 3]
            yhat = (
                predict(cube, weights)[idx] if np.ptp(cube) > 0 else np.zeros(len(loc))
            )
            raw = (cube[idx].astype(float) - cube.mean()) / max(1.0e-6, cube.std())
            assert np.isfinite(yhat).all() and np.all((0 <= yhat) & (yhat <= 1))
            records.append((k, digest(b), y, raw, yhat))
            if len(records) % 10 == 0:
                print("scored blocks", len(records), flush=True)
    assert len(records) == len(
        points
    ), "Missing voxels. Retry from cache, never drop a failed block."
    keys = [r[0] for r in records]
    n, ids = connected_components(
        (cdist(keys, keys, "chebyshev") <= 1).astype(int), directed=False
    )
    if digest("".join(r[1] for r in records).encode()) != DIGEST_LIST_SHA:
        raise ValueError("The ordered holdout data digests changed")
    assert len(set(r[1] for r in records)) == len(records)
    training_hashes = {
        r.split(",")[-1]
        for r in (HERE / "results/blocks.csv").read_text().splitlines()[1:]
    }
    assert not training_hashes.intersection(r[1] for r in records)
    report = {
        "source": "PHercParis4 same acquisition, no refit",
        "min_grid_separation": 3,
        "weight_sha256": digest(weightfile.read_bytes()),
        "blocks": len(records),
        "connected_groups": int(n),
        "voxels": sum(len(r[2]) for r in records),
        "positive": sum(int(r[2].sum()) for r in records),
    }
    y = np.concatenate([r[2] for r in records])
    stats = []
    for i, tag in [(3, "intensity_z"), (4, "frozen_model")]:
        p = np.concatenate([r[i] for r in records])
        auc = np.array([roc_auc_score(r[2], r[i]) for r in records])
        report[tag] = {
            "pooled_auc": float(roc_auc_score(y, p)),
            "pooled_ap": float(average_precision_score(y, p)),
            "average_block_auc": float(auc.mean()),
        }
        stats.append(auc)
    delta = stats[1] - stats[0]
    totals = np.bincount(ids, weights=delta)
    counts = np.bincount(ids)
    sample = np.random.default_rng(20261227).integers(0, n, (5000, n))
    boot = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
    report["paired_block_auc"] = {
        "higher": int((delta > 1e-12).sum()),
        "lower": int((delta < -1e-12).sum()),
        "tie": int((abs(delta) <= 1e-12).sum()),
        "delta": float(delta.mean()),
        "group_bootstrap_95pct": np.quantile(boot, [0.025, 0.975]).tolist(),
    }
    # Sparse annotations lead to coarse scores within a cube. Check dependence on the largest cube.
    largest = int(np.argmax([len(r[2]) for r in records]))
    mask = np.repeat(np.arange(len(records)) != largest, [len(r[2]) for r in records])
    report["two_label_blocks"] = sum(len(r[2]) == 2 for r in records)
    report["largest_block_n"] = len(records[largest][2])
    report["without_largest_auc"] = {
        tag: float(
            roc_auc_score(y[mask], np.concatenate([r[i] for r in records])[mask])
        )
        for i, tag in [(3, "intensity_z"), (4, "frozen_model")]
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    test()
