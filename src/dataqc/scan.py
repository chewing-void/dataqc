"""Run all operators over a dataset and collect per-episode results."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .dataset import LeRobotSource
from .ops import OPS, Context, find_duplicates


# Known state layouts that info.json does not describe (feature names are often just motor_0..N).
# DROID: state = [x, y, z, roll, pitch, yaw (extrinsic xyz Euler), gripper].
PRESETS = {"droid": {"state.euler_dims": [3, 4, 5], "state.euler_seq": "xyz"}}


def resolve_cfg(root, cfg=None) -> dict:
    name = Path(root).name.lower()
    pre = next((v for k, v in PRESETS.items() if k in name), {})
    return {**pre, **(cfg or {})}


def load_episodes(root, cams=None, cache_dir=None, with_video=True):
    src = LeRobotSource(root)
    vid = src.video_features(cams=cams, cache_dir=cache_dir, progress=False) if with_video else {}
    return src, list(src.episodes(video_cache=vid))


def run_ops(episodes, ctx, ops=None):
    rows = []
    for e in episodes:
        r = {"episode": e.index, "length": e.length, "task": e.task, "ops": {}}
        for name, fn in OPS.items():
            if ops and name not in ops:
                continue
            if name in ("static", "consistency") and e.state is None:
                continue
            res = fn(e, ctx)
            r["ops"][name] = asdict(res)
        r["flags"] = [n for n, v in r["ops"].items() if v["flag"]]
        rows.append(r)
    return rows


def scan(root, out_dir=None, cams=None, cfg=None, cache_dir=None, gripper_dim=-1):
    src, eps = load_episodes(root, cams, cache_dir)
    ctx = Context(eps, resolve_cfg(root, cfg), gripper_state_dim=gripper_dim, gripper_action_dim=gripper_dim)
    rows = run_ops(eps, ctx)
    dups, dup_thr = find_duplicates(eps, ctx)
    dup_ids = {i for p in dups for i in p[:2]}
    for r in rows:
        if r["episode"] in dup_ids:
            r["flags"].append("duplicate")
    summary = {
        "dataset": str(root), "version": src.version, "fps": src.fps, "episodes": len(rows),
        "cameras": list(eps[0].video) if eps else [],
        "consistency_lag": ctx.consist["lag"] if ctx.consist else None,
        "consistency_r2": {k: round(v, 3) for k, v in (ctx.consist or {}).get("r2", {}).items()},
        "sync_lag": ctx.sync_lag,
        "flag_counts": {n: sum(n in r["flags"] for r in rows) for n in list(OPS) + ["duplicate"]},
        "clean_episodes": sum(not r["flags"] for r in rows),
        "duplicate_pairs": dups, "duplicate_dist_threshold": round(dup_thr, 4),
        "stray_data_files": len(getattr(src, "stray_data_files", [])),   # files outside info.json's data_path
        "gripper": ctx.has_gripper,
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_js))
        (out / "episodes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=_js))
    return summary, rows, ctx, eps


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
