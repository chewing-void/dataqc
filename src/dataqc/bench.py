"""Injection benchmark: per-operator recall on synthetic corruptions with known ground truth.

Protocol
--------
1. Load the dataset, fit a Context on the *original* episodes (unsupervised, no labels involved).
2. Run every operator on the original episodes -> base flags. The base flag rate of an operator is
   an upper bound on its false-positive rate (some base flags are real problems; see the manual
   audit for precision).
3. For each injector x strength, sample N episodes that the target operator did NOT flag originally,
   corrupt each one, re-run the operators with the same Context, and count:
     recall     = fraction where the target operator now fires
     cross-talk = fraction where some other operator fires that did not fire on the original
4. Near-duplicates are dataset-level: the corrupted copy is matched against all original episodes and
   counts as detected only if it pairs with its source.
"""
from __future__ import annotations

import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

from .inject import INJECTORS
from .ops import OPS, Context, episode_signature, find_duplicates, sig_dist
from .scan import _js, load_episodes, resolve_cfg, run_ops


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


# Strengths at or above an operator's configured threshold ("in spec"); below it a miss is by design.
# None = the operator has no threshold directly comparable to the injection strength.
SPEC = {
    "ts_jitter": lambda s, c: s > c["timing.jitter_frac"],
    "idle": lambda s, c: s >= c["static.flag_mid_s"],
    "action_spike": lambda s, c: s > c["spike.k"],
    "gripper_chatter": lambda s, c: s >= c["gripper.max_toggles"],
    "video_offset": lambda s, c: s >= c["sync.flag_lag"],
    "freeze": lambda s, c: s >= c["image.freeze_s"],
}


def _flags(e, ctx):
    return set(run_ops([e], ctx)[0]["flags"])


def run_bench(root, out_dir=None, cache_dir=None, n_eps=40, seed=0, image_cam=None, cfg=None,
              gripper_dim=-1, injectors=None, min_len_s=3.0, log=print):
    t0 = time.time()
    src, eps = load_episodes(root, cache_dir=cache_dir)
    ctx = Context(eps, resolve_cfg(root, cfg), gripper_state_dim=gripper_dim, gripper_action_dim=gripper_dim)
    by_idx = {e.index: e for e in eps}
    base = {e.index: _flags(e, ctx) for e in eps}
    n = len(eps)
    base_rate = {op: sum(op in f for f in base.values()) / n for op in OPS}

    # dataset-level duplicates on the originals (base rate for the duplicate detector)
    sigs = np.stack([episode_signature(e, ctx) for e in eps])
    lens = np.array([e.length for e in eps])
    ids = np.array([e.index for e in eps])
    tol = ctx.cfg["dup.len_tol"]
    dup_pairs, dup_thr = find_duplicates(eps, ctx)
    base_dup = {i for p in dup_pairs for i in p[:2]}
    base_rate["duplicate"] = len(base_dup) / n
    for i in base_dup:
        base[i].add("duplicate")

    if image_cam is None:
        cams = list(eps[0].video)
        image_cam = next((c for c in cams if "wrist" in c), cams[0] if cams else None)
    log(f"[bench] {n} episodes, context fitted in {time.time() - t0:.1f}s; image cam = {image_cam}")

    rng0 = np.random.default_rng(seed)
    min_len = int(min_len_s * src.fps)
    frame_cache = {}
    results = []
    for name, (fn, target, strengths, needs_frames) in INJECTORS.items():
        if injectors and name not in injectors:
            continue
        pool = [e.index for e in eps if target not in base[e.index] and e.length >= min_len]
        if (needs_frames and image_cam is None) or (target == "gripper" and not ctx.has_gripper):
            log(f"  {name:16s} skipped (not applicable to this dataset)")
            continue
        pick = sorted(rng0.choice(pool, size=min(n_eps, len(pool)), replace=False).tolist())
        for s in strengths:
            det, xt, xt_ops, used = 0, 0, {}, 0
            for ei in pick:
                e = by_idx[ei]
                rng = np.random.default_rng([seed, ei, zlib.crc32(name.encode()), int(s * 1000)])
                kw = {}
                if needs_frames:
                    if ei not in frame_cache:
                        frame_cache[ei] = src.episode_frames(ei, image_cam)[0]
                    kw = {"frames": frame_cache[ei], "cam": image_cam}
                bad = fn(e, ctx, s, rng, **kw)
                used += 1
                if target == "duplicate":
                    dist = sig_dist(sigs @ episode_signature(bad, ctx))
                    ok = (dist < dup_thr) & (np.abs(lens - bad.length) <= tol * np.maximum(lens, bad.length))
                    hit = bool(ok[ids == ei].any())
                    new = set()
                else:
                    f = _flags(bad, ctx)
                    hit = target in f
                    new = f - base[ei] - {target}
                det += hit
                if new:
                    xt += 1
                    for o in new:
                        xt_ops[o] = xt_ops.get(o, 0) + 1
            sp = SPEC.get(name)
            row = {"injector": name, "target": target, "strength": s, "n": used,
                   "above_threshold": None if sp is None else bool(sp(s, ctx.cfg)),
                   "recall": round(det / max(used, 1), 3), "recall_ci95": wilson(det, used),
                   "crosstalk": round(xt / max(used, 1), 3), "crosstalk_ops": xt_ops}
            results.append(row)
            log(f"  {name:16s} {target:12s} s={s:<5} recall={row['recall']:.2f} {row['recall_ci95']} "
                f"xtalk={row['crosstalk']:.2f} {xt_ops or ''}")

    report = {"dataset": str(root), "episodes": n, "seed": seed, "n_per_cell": n_eps,
              "image_cam": image_cam, "cfg": ctx.cfg,
              "base_flag_rate": {k: round(v, 3) for k, v in base_rate.items()},
              "results": results, "seconds": round(time.time() - t0, 1)}
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "bench.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=_js))
        (out / "bench.md").write_text(to_markdown(report))
    return report


def to_markdown(r) -> str:
    L = [f"# Injection benchmark: `{Path(r['dataset']).name}`", "",
         f"{r['episodes']} episodes, {r['n_per_cell']} sampled per cell, seed {r['seed']}, "
         f"image corruptions on `{r['image_cam']}`.", "",
         "Recall is measured only on episodes the target operator did not flag before injection. "
         "Base flag rate = share of original episodes flagged (upper bound on the false-positive rate). "
         "Cross-talk = share of corrupted episodes where some *other* operator newly fires.", "",
         "`above thr.`: whether the strength exceeds the operator's configured threshold "
         "(no = a miss is expected by design; – = no directly comparable threshold).", "",
         "| injector | target op | strength | above thr. | recall | 95% CI | cross-talk | base flag rate |",
         "|---|---|---|---|---|---|---|---|"]
    for x in r["results"]:
        lo, hi = x["recall_ci95"]
        at = {True: "yes", False: "no", None: "–"}[x["above_threshold"]]
        L.append(f"| {x['injector']} | {x['target']} | {x['strength']} | {at} | {x['recall']:.2f} | "
                 f"[{lo:.2f}, {hi:.2f}] | {x['crosstalk']:.2f} | {r['base_flag_rate'][x['target']]:.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    ap.add_argument("--cache")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--min-len-s", type=float, default=3.0)
    a = ap.parse_args()
    run_bench(a.root, a.out, a.cache, a.n, a.seed, injectors=a.only, min_len_s=a.min_len_s)
