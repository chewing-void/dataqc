"""Lightweight rule-based annotation of LeRobot episodes.

Per episode:
  - gripper events (grasp / release) from the gripper command, each checked against the gripper state
    (was the command executed, and with what delay)
  - sub-task segments: reach -> hold -> move -> ... -> retreat, plus idle segments
  - completion time: the last frame with arm motion before the trailing idle

Evaluation against the ground truth each dataset actually has is in `evaluate_*` (see README for the
pre-registered protocol).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .ops import Context, op_static
from .scan import _js, load_episodes, resolve_cfg

CLOSE_HI, CLOSE_LO = 0.7, 0.3      # hysteresis on the normalised command (in the "closed" direction)
EXEC_FRAC = 0.2                    # the gripper state must move >= 20% of its range ...
EXEC_WINDOW_S = 1.0                # ... within 1 s of the command to count as executed


class Annotator:
    def __init__(self, episodes, ctx: Context):
        self.ctx = ctx
        self.has_gripper = ctx.has_gripper and episodes[0].state is not None
        if not self.has_gripper:
            return
        g0 = np.array([self._g(e)[0] for e in episodes if e.length])
        self.open_low = bool(np.median(g0) < 0.5)              # gripper is open at t=0 in (almost) every demo
        s = np.concatenate([e.state[:, ctx.gs] for e in episodes])
        self.s_lo, self.s_hi = np.percentile(s, 1), np.percentile(s, 99)

    def _g(self, e):
        c = self.ctx
        return (e.action[:, c.ga] - c.g_lo) / max(c.g_hi - c.g_lo, 1e-9)

    def closed_cmd(self, e) -> np.ndarray:
        """Binary 'gripper commanded closed' per frame, with hysteresis."""
        g = self._g(e)
        g = g if self.open_low else 1.0 - g                     # now: high = closed
        out, state = np.zeros(len(g), bool), bool(g[0] > 0.5)
        for i, v in enumerate(g):
            if not state and v > CLOSE_HI:
                state = True
            elif state and v < CLOSE_LO:
                state = False
            out[i] = state
        return out

    def events(self, e):
        if not self.has_gripper:
            return []
        cl = self.closed_cmd(e)
        s = e.state[:, self.ctx.gs]
        rng = max(self.s_hi - self.s_lo, 1e-9)
        w = int(round(EXEC_WINDOW_S * e.fps))
        ev = []
        for t in np.where(np.diff(cl.astype(int)) != 0)[0] + 1:
            kind = "grasp" if cl[t] else "release"
            seg = np.abs(s[t: t + w + 1] - s[max(t - 1, 0)]) / rng
            hit = np.where(seg >= EXEC_FRAC)[0]
            lag = np.where(seg >= EXEC_FRAC / 2)[0]
            ev.append({"t": int(t), "type": kind, "executed": bool(len(hit)),
                       "lag_s": round(float(lag[0]) / e.fps, 3) if len(lag) else None})
        return ev

    def completion_frame(self, e) -> int:
        active = np.where(self.ctx.motion(e) >= self.ctx.cfg["static.motion_thr"])[0]
        return int(active[-1]) if len(active) else e.length - 1

    def annotate(self, e) -> dict:
        ev = self.events(e)
        segs, cur, label, n_grasp = [], 0, "reach", 0
        for x in ev:
            if x["t"] > cur:
                segs.append((cur, x["t"], label))
            cur = x["t"]
            if x["type"] == "grasp":
                n_grasp += 1
                label = f"hold_{n_grasp}"
            else:
                label = "move" if x is not ev[-1] else "retreat"
        if cur < e.length:
            segs.append((cur, e.length, label if ev else "motion"))
        idle = [(s, t, lab) for s, t, lab in op_static(e, self.ctx).segments]
        closed_end = bool(self.closed_cmd(e)[-1]) if self.has_gripper else None
        return {"episode": e.index, "task": e.task, "length": e.length, "fps": e.fps,
                "events": ev, "segments": [{"start": int(s), "end": int(t), "label": l} for s, t, l in segs],
                "idle": [{"start": int(s), "end": int(t), "label": l} for s, t, l in idle],
                "n_grasps": n_grasp, "n_unexecuted": sum(not x["executed"] for x in ev),
                "ends_closed": closed_end, "completion_frame": self.completion_frame(e)}


def annotate_dataset(root, out_dir=None, cache_dir=None, with_video=False):
    src, eps = load_episodes(root, cache_dir=cache_dir, with_video=with_video)
    ctx = Context(eps, resolve_cfg(root))
    ann = Annotator(eps, ctx)
    rows = [ann.annotate(e) for e in eps]
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "annotations.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=_js) + "\n")
    return rows, eps, ctx, ann


# ---------------------------------------------------------------- evaluation
def auc(pos_scores, neg_scores) -> float:
    """P(score_pos > score_neg) + 0.5 P(tie)  (Mann-Whitney)."""
    p, n = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    gt = (p[:, None] > n[None]).mean()
    eq = (p[:, None] == n[None]).mean()
    return float(gt + 0.5 * eq)


def auc_ci(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    bs = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return (round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3))


def evaluate_success(rows, eps, scan_rows):
    """droid-style: success = reward 1 at the last step. 'Positive' class = failure (hypotheses: failure scores higher)."""
    fails = {e.index for e in eps if float(np.nan_to_num(e.extra.get("next.reward", [0])[-1])) == 0}
    qc = {r["episode"]: len(r["flags"]) for r in scan_rows}
    static = {r["episode"]: r["ops"].get("static", {}).get("score", 0.0) for r in scan_rows}
    feats = {
        "qc_flags": lambda r: qc[r["episode"]],
        "n_grasps": lambda r: r["n_grasps"],
        "n_unexecuted_gripper_cmds": lambda r: r["n_unexecuted"],
        "duration_s": lambda r: r["length"] / r["fps"],
        "ends_closed": lambda r: float(bool(r["ends_closed"])),
        "idle_fraction": lambda r: static[r["episode"]],
    }
    out = {"n_success": len(rows) - len(fails), "n_failure": len(fails), "features": {}}
    for name, f in feats.items():
        pos = [f(r) for r in rows if r["episode"] in fails]
        neg = [f(r) for r in rows if r["episode"] not in fails]
        a = auc(pos, neg)
        out["features"][name] = {"auc_failure_higher": round(a, 3), "ci95": auc_ci(pos, neg),
                                 "mean_failure": round(float(np.mean(pos)), 3),
                                 "mean_success": round(float(np.mean(neg)), 3)}
    return out


def evaluate_completion(rows, eps):
    """cable_routing-style: ground truth = the frame with reward 1."""
    gt = {}
    for e in eps:
        r = np.nan_to_num(np.asarray(e.extra.get("next.reward", []), float))
        if r.sum() == 1:
            gt[e.index] = int(np.argmax(r))
    err, base = [], []
    for r in rows:
        if r["episode"] in gt:
            g = gt[r["episode"]]
            err.append(abs(r["completion_frame"] - g) / r["fps"])
            base.append(abs(r["length"] - 1 - g) / r["fps"])
    err, base = np.array(err), np.array(base)
    return {"n": int(len(err)),
            "median_abs_err_s": round(float(np.median(err)), 3), "p90_abs_err_s": round(float(np.percentile(err, 90)), 3),
            "baseline_last_frame_median_abs_err_s": round(float(np.median(base)), 3),
            "baseline_last_frame_p90_abs_err_s": round(float(np.percentile(base, 90)), 3),
            "frac_better_than_baseline": round(float((err < base).mean()), 3),
            "frac_equal_to_baseline": round(float((err == base).mean()), 3)}


def evaluate_gripper(rows):
    ev = [x for r in rows for x in r["events"]]
    if not ev:
        return {"events": 0}
    lags = [x["lag_s"] for x in ev if x["lag_s"] is not None]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r["n_grasps"])
    agree = [Counter(v).most_common(1)[0][1] / len(v) for v in by_task.values() if len(v) >= 5]
    n_in_mode = sum(Counter(v).most_common(1)[0][1] for v in by_task.values() if len(v) >= 5)
    n_tasks_eps = sum(len(v) for v in by_task.values() if len(v) >= 5)
    return {"events": len(ev), "grasps": sum(x["type"] == "grasp" for x in ev),
            "executed_frac": round(float(np.mean([x["executed"] for x in ev])), 3),
            "response_lag_s_median": round(float(np.median(lags)), 3) if lags else None,
            "grasps_per_episode": dict(sorted(Counter(r["n_grasps"] for r in rows).items())),
            "tasks_with_>=5_episodes": len(agree),
            "episodes_whose_grasp_count_equals_task_mode": round(n_in_mode / max(n_tasks_eps, 1), 3)}


if __name__ == "__main__":
    report = {}
    # droid_100: success
    rows, eps, ctx, ann = annotate_dataset("data/lerobot__droid_100", "out/droid_100")
    scan_rows = json.loads(Path("out/droid_100/episodes.json").read_text())
    report["droid_100"] = {"success": evaluate_success(rows, eps, scan_rows), "gripper": evaluate_gripper(rows)}
    # cable_routing: completion time (no gripper)
    rows, eps, ctx, ann = annotate_dataset("data/lerobot__berkeley_cable_routing", "out/cable_routing")
    report["cable_routing"] = {"completion": evaluate_completion(rows, eps)}
    # mutex: gripper events and within-task consistency
    rows, eps, ctx, ann = annotate_dataset("data/lerobot__utaustin_mutex", "out/mutex")
    report["utaustin_mutex"] = {"gripper": evaluate_gripper(rows)}
    Path("out/annotate_eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=_js))
    print(json.dumps(report, indent=1, ensure_ascii=False, default=_js))
