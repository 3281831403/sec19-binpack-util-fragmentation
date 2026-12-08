"""Benchmark: print decision quality and artifact size with threshold verdicts.

--scale small uses a routine-size workload, --scale large uses a much bigger one;
Both scales apply the same thresholds as the acceptance tests.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import binfit as mod  # noqa: E402

TITLE = "sec19-binpack-util-fragmentation"
QUALITY_MIN = 0.89
SIZE_MAX = 176
_D = 2
_K = 6
_SEED = 20101

_PRIMARY = (
    (0.6873, 0.5633),
    (0.3425, 0.9055),
    (0.5028, 0.0330),
    (0.3604, 0.8876),
    (0.0334, 0.4968),
    (0.6828, 0.2595),
)
_SECONDARY = (
    (0.7161, 0.8821),
    (0.1045, 0.6917),
    (0.3728, 0.3254),
    (0.5210, 0.6108),
    (0.3286, 0.6202),
    (0.9758, 0.1309),
)
_WEIGHTS = (0.55, 0.45)
_COMBO = "max"
_JITTER = 0.024

_SCALES = {
    "small": dict(n_train=40, n_query=40),
    "large": dict(n_train=600, n_query=120),
}


def _u(seed, salt):
    x = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B + 0x7F4A7C15) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x27D4EB2F) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return (x >> 8) / 16777216.0


def _cost(inst, action):
    feats = inst["f"]
    first = _WEIGHTS[0] * sum((feats[j] - _PRIMARY[action][j]) ** 2 for j in range(_D))
    second = _WEIGHTS[1] * sum((feats[j] - _SECONDARY[action][j]) ** 2 for j in range(_D))
    total = (first if first > second else second) if _COMBO == "max" else first + second
    return total + _JITTER * _u(inst["k"], action)


def _best(inst):
    return min(range(_K), key=lambda a: (_cost(inst, a), a))


def _gain(inst, action):
    costs = [_cost(inst, a) for a in range(_K)]
    low = min(costs)
    high = max(costs)
    span = high - low
    if span < 1e-9:
        return 1.0 if costs[action] <= low + 1e-9 else 0.0
    return max(0.0, min(1.0, (high - costs[action]) / span))


def _workload(scale):
    cfg = _SCALES[scale]
    rng = random.Random(_SEED + (0 if scale == "small" else 1))
    samples = []
    for i in range(cfg["n_train"]):
        inst = {"k": i + 1, "f": [round(rng.random(), 6) for _ in range(_D)]}
        samples.append({"f": list(inst["f"]), "a": int(_best(inst))})
    queries = [
        {"k": cfg["n_train"] + 1 + i, "f": [round(rng.random(), 6) for _ in range(_D)]}
        for i in range(cfg["n_query"])
    ]
    return samples, queries


def run(scale):
    samples, queries = _workload(scale)
    model = mod.fit(samples)
    data = mod.serialize(model)
    restored = mod.deserialize(bytes(data))
    preds = mod.score(restored, queries)
    hits = 0.0
    for inst, action in zip(queries, preds):
        hits += _gain(inst, int(action))
    return hits / len(queries), len(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description="quality and size benchmark: " + TITLE)
    parser.add_argument("--scale", choices=sorted(_SCALES), default="small")
    args = parser.parse_args(argv)
    quality, size = run(args.scale)
    ok_quality = quality >= QUALITY_MIN
    ok_size = size <= SIZE_MAX
    print("%s scale=%s quality=%.4f (min %.2f) size=%d bytes (max %d)"
          % (TITLE, args.scale, quality, QUALITY_MIN, size, SIZE_MAX))
    print("quality=%s size=%s verdict=%s"
          % ("PASS" if ok_quality else "FAIL", "PASS" if ok_size else "FAIL",
             "PASS" if ok_quality and ok_size else "FAIL"))
    return 0 if ok_quality and ok_size else 1


if __name__ == "__main__":
    sys.exit(main())