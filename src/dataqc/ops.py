"""Quality-control operators.

Every operator takes an Episode plus a dataset-level Context (robust statistics fitted on the
whole dataset, so thresholds adapt to the robot, units and control frequency) and returns an
OpResult. Thresholds live in Context.cfg and can be overridden from the CLI / a JSON file.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dataset import Episode

DEFAULT_CFG = {
    "timing.jitter_frac": 0.25,        # |dt - 1/fps| above this fraction of a period is jitter
    "timing.gap_frac": 1.5,            # dt above this many periods is a dropped frame
    "static.motion_thr": 0.05,         # per-frame motion below this (in units of typical step) is idle
    "static.min_s": 1.0,               # idle segments shorter than this are ignored
    "static.flag_edge_s": 1.0,         # idle at the start/end longer than this is flagged
    "static.flag_mid_s": 2.0,          # idle in the middle longer than this is flagged
    "spike.k": 3.0,                    # Hampel residual above k x (dataset 99th percentile) ...
    "spike.iso": 0.5,                  # ... while both neighbours stay below iso x threshold (isolated impulse)
                                       # ... and the frame leaves the line joining its neighbours by > k (it jumps
                                       #     out and back; a stop/start edge that stays at the new level does not)
    "gripper.lo": 0.3, "gripper.hi": 0.7,   # hysteresis on the normalised gripper signal
    "gripper.window_s": 1.0, "gripper.max_toggles": 3,
    "consist.max_lag_s": 0.5,          # search action->state lags within +-0.5 s
    "consist.z": 4.0,                  # episode residual robust z-score above this is flagged
    "consist.min_gain": 0.10,          # a different lag must reduce the residual by >10% to count ...
    "consist.min_shift": 2,            # ... and differ from the dataset lag by >= 2 frames (adjacent lags are
                                       #     often statistically indistinguishable on short episodes)
    "consist.min_rows_s": 2.0,
    "state.euler_dims": None,          # e.g. [3, 4, 5]: these state dims are Euler angles; they are replaced by
    "state.euler_seq": "xyz",          # an integrated frame-to-frame rotation vector (no gimbal-lock blow-ups)         # the lag-shift test needs >= 2 s of rows common to all lags
    "sync.max_lag": 5, "sync.min_corr": 0.3, "sync.flag_lag": 2,
    "sync.margin": 0.1,                # best lag must beat the reference lag correlation by this much ...
    "sync.z": 2.0,                     # ... and by >= z standard errors (SE of a correlation ~ 1/sqrt(n))
    "sync.hp_s": 0.5,
    "sync.min_s": 3.0,                 # cross-correlation needs >= 3 s of frames to be meaningful                  # high-pass both motion signals (subtract a +-0.5 s mean) -> sharper peak
    "image.blur_ratio": 0.25,          # frame sharpness below this ratio of the episode median is blurry
    "image.blur_cam_ratio": 0.2,       # episode median sharpness below this ratio of the camera median: whole episode blurry
    "image.expo_ratio": 0.4,           # frame brightness below ratio (or above 1/ratio) x episode median: exposure jump
    "image.bad_frac": 0.2,             # flag a camera if more than this fraction of frames is bad
    "image.dark": 20.0, "image.bright": 235.0, "image.sat_frac": 0.25,
    "image.freeze_diff": 0.3,          # mean abs pixel diff (0-255) below this is a repeated frame
    "image.freeze_s": 0.5,             # repeated frames while the robot moves, longer than this
    "dup.nn_ratio": 0.2,               # signature distance below this x the dataset's median nearest-neighbour
                                       # distance is a near-duplicate (adaptive: same-scene datasets are all similar)
    "dup.len_tol": 0.05,
}


@dataclass
class OpResult:
    flag: bool
    score: float
    info: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)    # [(start_frame, end_frame, label)]


# ---------------------------------------------------------------- helpers
def unwrap_angles(x: np.ndarray) -> np.ndarray:
    """Unwrap any dimension that jumps by more than pi (Euler angles wrapping at +-pi)."""
    x = x.copy()
    for d in range(x.shape[1]):
        if np.any(np.abs(np.diff(x[:, d])) > np.pi):
            x[:, d] = np.unwrap(x[:, d])
    return x


def runs(mask: np.ndarray):
    """[(start, end_exclusive)] of consecutive True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def rolling_median(x: np.ndarray, w: int = 3) -> np.ndarray:
    pad = np.pad(x, ((w, w), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1, axis=0)
    return np.median(win, axis=-1)


def zscore(x):
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else x * 0


# ---------------------------------------------------------------- context
class Context:
    """Dataset-level statistics used to make every threshold scale-free."""

    def __init__(self, episodes: list[Episode], cfg: dict | None = None,
                 gripper_state_dim: int = -1, gripper_action_dim: int = -1):
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.gs, self.ga = gripper_state_dim, gripper_action_dim
        self.fps = episodes[0].fps
        S = [self.arm_state(e) for e in episodes if e.state is not None and len(e.ts) > 2]
        A = [self.arm_action(e) for e in episodes if e.action is not None and len(e.ts) > 2]
        # typical per-dimension step size (75th percentile of |delta|) -> motion units
        if S:
            dS = np.concatenate([np.abs(np.diff(s, axis=0)) for s in S])
            self.step_scale = np.maximum(np.percentile(dS, 75, axis=0), 1e-6)
        # scale of Hampel residuals of the action. Teleop actions are often exactly 0, so the MAD
        # collapses to 0; the 99th percentile is a robust, non-degenerate scale.
        if A:
            R = np.abs(np.concatenate([a - rolling_median(a) for a in A]))
            self.act_scale = np.maximum(np.percentile(R, 99, axis=0), 1e-6)
            # constant action dimensions (padding, unused DoF) are ignored by the spike operator
            self.act_active = np.concatenate(A).std(axis=0) > 1e-9
        # gripper range; a constant gripper channel means the robot has none (or it is unused)
        g = [e.action[:, self.ga] for e in episodes if e.action is not None]
        g = np.concatenate(g) if g else np.zeros(1)
        self.g_lo, self.g_hi = np.percentile(g, 1), np.percentile(g, 99)
        self.has_gripper = bool(self.g_hi - self.g_lo > 1e-6)
        self.lags = max(2, int(round(self.cfg["consist.max_lag_s"] * self.fps)))
        # action -> state consistency models, one ridge regression per lag
        self.consist = self._fit_consistency(episodes) if S and A else None
        # per-camera median of the episodes' median (contrast-normalised) sharpness
        self.cam_sharp = {}
        for e in episodes:
            for cam, f in e.video.items():
                if len(f["sharp"]):
                    self.cam_sharp.setdefault(cam, []).append(np.median(f["sharp"]))
        self.cam_sharp = {c: float(np.median(v)) for c, v in self.cam_sharp.items()}
        # typical camera/state lag per camera (some rigs have a constant 1-frame latency)
        self.sync_lag = None
        lags = {}
        for e in episodes:
            if e.state is None:
                continue
            for cam in e.video:
                k, cc = _sync_lag(e, self, cam)
                if k is not None and cc >= self.cfg["sync.min_corr"]:
                    lags.setdefault(cam, []).append(k)
        self.sync_lag = {c: int(np.median(v)) for c, v in lags.items()}

    def arm_state(self, e: Episode):
        st = e.state
        dims = self.cfg.get("state.euler_dims")
        if dims:
            from scipy.spatial.transform import Rotation
            st = st.copy()
            R = Rotation.from_euler(self.cfg["state.euler_seq"], st[:, dims])
            d = (R[1:] * R[:-1].inv()).as_rotvec()               # frame-to-frame rotation (spatial frame)
            st[:, dims] = np.vstack([np.zeros((1, 3)), np.cumsum(d, axis=0)])
        s = np.delete(st, self.gs % st.shape[1], axis=1)
        return unwrap_angles(s)

    def arm_action(self, e: Episode):
        return np.delete(e.action, self.ga % e.action.shape[1], axis=1)

    def motion(self, e: Episode) -> np.ndarray:
        """Per-frame motion in units of the typical step, including the gripper (T,)."""
        ds = np.abs(np.diff(self.arm_state(e), axis=0)) / self.step_scale
        m = ds.max(axis=1)
        g = np.abs(np.diff(e.state[:, self.gs])) / max(self.g_hi - self.g_lo, 1e-6) / 0.02
        m = np.maximum(m, g)
        return np.concatenate([[m[0] if len(m) else 0.0], m])

    # --- consistency: Delta state_{t+k} ~ W action_t  (works for velocity and delta actions) ---
    def _design(self, e: Episode, k: int, common: bool = False):
        a, s = self.arm_action(e), self.arm_state(e)
        ds = np.diff(s, axis=0) / self.step_scale       # (T-1,) ds[t] = s[t+1]-s[t]
        T = len(ds)
        t = np.arange(T)
        # common=True: the same rows for every lag, so per-episode residuals are comparable across lags
        t = t[(t >= self.lags) & (t < T - self.lags)] if common else t[(t + k >= 0) & (t + k < T)]
        X = np.hstack([a[t], np.ones((len(t), 1))])
        return X, ds[t + k]

    def _fit_consistency(self, episodes):
        L = self.lags
        models, r2 = {}, {}
        for k in range(-L, L + 1):
            Xs, Ys = zip(*[self._design(e, k) for e in episodes if e.length > 2 * L + 3])
            X, Y = np.vstack(Xs), np.vstack(Ys)
            W = np.linalg.solve(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ Y)
            res = Y - X @ W
            models[k] = W
            r2[k] = 1 - res.var() / max(Y.var(), 1e-12)
        k0 = max(r2, key=r2.get)
        base = [self._episode_resid(e, models[k0], k0) for e in episodes if e.length > 2 * L + 3]
        med = float(np.median(base))
        return {"models": models, "r2": r2, "lag": k0, "res_med": med,
                "res_mad": float(1.4826 * np.median(np.abs(np.asarray(base) - med))) + 1e-9}

    def _episode_resid(self, e, W, k):
        """Trimmed RMS residual: the largest 10% of rows are dropped, so a few isolated action spikes
        (the spike operator's job) do not make the whole episode look inconsistent."""
        X, Y = self._design(e, k, common=True)
        r = ((Y - X @ W) ** 2).sum(axis=1)
        r = np.sort(r)[: max(1, int(np.ceil(0.9 * len(r))))]
        return float(np.sqrt(r.mean() / Y.shape[1]))


# ---------------------------------------------------------------- operators
def op_timing(e: Episode, ctx: Context) -> OpResult:
    c, p = ctx.cfg, 1.0 / e.fps
    dt = np.diff(e.ts)
    nonmono = int((dt <= 0).sum())
    gaps = np.where(dt > c["timing.gap_frac"] * p)[0]
    dropped = int(np.round(dt[gaps] / p - 1).sum()) if len(gaps) else 0
    jitter = np.abs(dt - p) / p
    fi_gaps = int((np.diff(e.frame_index) != 1).sum())
    flag = nonmono > 0 or dropped > 0 or fi_gaps > 0 or bool((jitter > c["timing.jitter_frac"]).any())
    return OpResult(flag, float(dropped + nonmono + fi_gaps),
                    {"dropped_frames": dropped, "non_monotonic": nonmono, "frame_index_gaps": fi_gaps,
                     "max_jitter_frac": round(float(jitter.max()) if len(jitter) else 0.0, 3)},
                    [(int(i), int(i) + 1, "gap") for i in gaps])


def op_static(e: Episode, ctx: Context) -> OpResult:
    c = ctx.cfg
    idle = ctx.motion(e) < c["static.motion_thr"]
    segs, flag, T = [], False, e.length
    for s, t in runs(idle):
        dur = (t - s) / e.fps
        if dur < c["static.min_s"]:
            continue
        where = "start" if s == 0 else "end" if t == T else "middle"
        segs.append((int(s), int(t), f"idle_{where}"))
        lim = c["static.flag_mid_s"] if where == "middle" else c["static.flag_edge_s"]
        flag |= dur >= lim
    idle_s = sum(t - s for s, t, _ in segs) / e.fps
    return OpResult(flag, idle_s / max(T / e.fps, 1e-6),
                    {"idle_seconds": round(idle_s, 2), "segments": len(segs)}, segs)


def op_spike(e: Episode, ctx: Context) -> OpResult:
    a = ctx.arm_action(e)
    z = (np.abs(a - rolling_median(a)) / ctx.act_scale)[:, ctx.act_active].max(axis=1)   # units of dataset p99
    k, iso = ctx.cfg["spike.k"], ctx.cfg["spike.iso"]
    nb = np.maximum(np.r_[0, z[:-1]], np.r_[z[1:], 0])                   # larger neighbour
    act = a[:, ctx.act_active] / ctx.act_scale[ctx.act_active]
    mid = np.vstack([act[:1], (act[:-2] + act[2:]) / 2, act[-1:]])      # line joining the two neighbours
    out_back = np.abs(act - mid).max(axis=1) > k                          # jumps out and comes back
    # teleop engage/release: a frame next to an all-zero command is a boundary, not an impulse (the last
    # command before release often carries a small jolt)
    zero = np.all(np.abs(a) < 1e-12, axis=1)
    edge = np.r_[False, zero[:-1]] | np.r_[zero[1:], False]
    idx = np.where((z > k) & (nb < iso * k) & out_back & ~edge)[0]
    return OpResult(len(idx) > 0, float(z.max()) if len(z) else 0.0,
                    {"spike_frames": int(len(idx)), "max_z_p99": round(float(z.max()), 1)},
                    [(int(i), int(i) + 1, "spike") for i in idx[:50]])


def op_gripper(e: Episode, ctx: Context) -> OpResult:
    c = ctx.cfg
    if not ctx.has_gripper:
        return OpResult(False, 0.0, {"skipped": "no gripper signal"})
    g = (e.action[:, ctx.ga] - ctx.g_lo) / max(ctx.g_hi - ctx.g_lo, 1e-6)
    state, toggles = g[0] > 0.5, []
    for i, v in enumerate(g):                       # hysteresis -> clean open/close events
        if state and v < c["gripper.lo"]:
            state = False; toggles.append(i)
        elif not state and v > c["gripper.hi"]:
            state = True; toggles.append(i)
    toggles = np.asarray(toggles)
    w = int(round(c["gripper.window_s"] * e.fps))
    worst, segs = 0, []
    for i, t in enumerate(toggles):
        n = int(((toggles >= t) & (toggles < t + w)).sum())
        if n > worst:
            worst = n
        if n >= c["gripper.max_toggles"]:
            segs.append((int(t), int(t) + w, "chatter"))
    return OpResult(worst >= c["gripper.max_toggles"], float(worst),
                    {"toggles": int(len(toggles)), "max_toggles_in_window": worst}, segs[:20])


def op_consistency(e: Episode, ctx: Context) -> OpResult:
    m, c = ctx.consist, ctx.cfg
    if m is None or e.length <= 2 * ctx.lags + 3:
        return OpResult(False, 0.0, {"skipped": True})
    k0 = m["lag"]
    W0 = m["models"][k0]
    # lag test: slide this episode against the *same* dataset model (fitted at the dataset lag k0) and ask which
    # time shift aligns it best. Models fitted at other lags are weak where the dataset relation is weak, which
    # would hide real shifts. The best shift must be a real minimum (both neighbours worse), not a residual that
    # keeps falling towards the search boundary.
    res = {k: ctx._episode_resid(e, W0, k) for k in m["models"]}
    best = alt = min(res, key=res.get)
    local_min = (alt - 1) in res and (alt + 1) in res and res[alt] < res[alt - 1] and res[alt] < res[alt + 1]
    z = (res[k0] - m["res_med"]) / m["res_mad"]
    rows = e.length - 1 - 2 * ctx.lags
    testable = rows >= c["consist.min_rows_s"] * e.fps
    lag_shift = (testable and local_min and abs(alt - k0) >= c["consist.min_shift"]
                 and res[alt] < (1 - c["consist.min_gain"]) * res[k0])
    return OpResult(bool(z > c["consist.z"] or lag_shift), float(z),
                    {"residual": round(res[k0], 3), "robust_z": round(float(z), 1),
                     "dataset_lag": k0, "episode_best_lag": int(best), "best_valid_lag": int(alt), "lag_shift": bool(lag_shift),
                     "lag_testable": bool(testable)})


def rankz(x: np.ndarray) -> np.ndarray:
    """z-scored ranks: a correlation on these is Spearman-like, robust to a few huge impulses."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    return zscore(np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64))


def highpass(x: np.ndarray, w: int) -> np.ndarray:
    """Subtract a centred moving average of half-width w (removes slow trends, sharpens correlation peaks)."""
    if w < 1:
        return x
    k = np.ones(2 * w + 1) / (2 * w + 1)
    return x - np.convolve(np.pad(x, w, mode="edge"), k, "valid")


def _sync_lag(e: Episode, ctx: Context, cam: str, full=False):
    f = e.video[cam]
    n = min(len(f["diff"]), e.length)
    if n < max(20, ctx.cfg["sync.min_s"] * e.fps):
        return (None, 0.0, {}) if full else (None, 0.0)
    w = int(round(ctx.cfg["sync.hp_s"] * e.fps))
    # brightness-normalised motion energy: invariant to exposure gain changes
    # (ranks: a sudden exposure change produces one huge frame difference that would dominate a Pearson correlation)
    vm = rankz(highpass(np.nan_to_num(f["diff"][:n]) / np.maximum(f["mean"][:n], 1.0), w))
    sm = rankz(highpass(ctx.motion(e)[:n], w))
    L = ctx.cfg["sync.max_lag"]
    cs = {}
    for k in range(-L, L + 1):      # corr(video_t, state_{t+k})
        a, b = (vm[: n - k], sm[k:]) if k >= 0 else (vm[-k:], sm[: n + k])
        cs[k] = float((a * b).mean())
    best = max(cs, key=cs.get)
    return (best, cs[best], cs) if full else (best, cs[best])


def op_sync(e: Episode, ctx: Context) -> OpResult:
    """Camera / state alignment: video motion energy should peak with the arm's motion."""
    c, info, flag = ctx.cfg, {}, False
    for cam, f in e.video.items():
        n_vid = len(f["diff"])
        if abs(n_vid - e.length) > 1:
            info[cam] = {"frame_count_mismatch": n_vid - e.length}
            flag = True
            continue
        lag, corr, cs = _sync_lag(e, ctx, cam, full=True)
        ref = (ctx.sync_lag or {}).get(cam, 0)
        interior = lag is not None and abs(lag) < c["sync.max_lag"]          # a peak at the search edge is not localised
        need = max(c["sync.margin"], c["sync.z"] / np.sqrt(max(n_vid, 1)))
        bad = (interior and corr >= c["sync.min_corr"] and abs(lag - ref) >= c["sync.flag_lag"]
               and corr - cs.get(ref, -1) >= need)
        info[cam.split(".")[-1]] = {"lag": lag, "corr": round(corr, 2)}
        flag |= bad
    return OpResult(flag, float(max([abs(v.get("lag") or 0) for v in info.values()] or [0])), info)


def op_image(e: Episode, ctx: Context) -> OpResult:
    c, info, flag, segs = ctx.cfg, {}, False, []
    moving = ctx.motion(e) >= c["static.motion_thr"] if e.state is not None else None
    for cam, f in e.video.items():
        if len(f["sharp"]) == 0:
            continue
        # blur, on contrast-normalised sharpness (so darkening alone is not "blur"):
        #  - frames far below the episode's own median (blurred segments; per-episode reference avoids
        #    confusing low-texture scenes with blur)
        #  - the whole episode far below the camera's typical sharpness (smudged lens / out of focus)
        med_sharp = float(np.median(f["sharp"]))
        blur = f["sharp"] < c["image.blur_ratio"] * med_sharp
        cam_ref = ctx.cam_sharp.get(cam)
        whole_blur = cam_ref is not None and med_sharp < c["image.blur_cam_ratio"] * cam_ref
        # exposure: absolute (near black / near white / saturated) or a jump relative to the episode median
        med_mean = max(float(np.median(f["mean"])), 1.0)
        expo = (f["mean"] < c["image.dark"]) | (f["mean"] > c["image.bright"]) | \
               (f["hi"] > c["image.sat_frac"]) | (f["lo"] > c["image.sat_frac"]) | \
               (f["mean"] < c["image.expo_ratio"] * med_mean) | (f["mean"] > med_mean / c["image.expo_ratio"])
        rep = np.nan_to_num(f["diff"], nan=1e9) < c["image.freeze_diff"]
        if moving is not None:
            n = min(len(rep), len(moving))
            rep = rep[:n] & moving[:n]
        frz = [(s, t) for s, t in runs(rep) if (t - s) / e.fps >= c["image.freeze_s"]]
        name = cam.split(".")[-1]
        why = [k for k, v in (("blur", blur.mean() > c["image.bad_frac"]), ("whole_blur", whole_blur),
                              ("exposure", expo.mean() > c["image.bad_frac"]), ("freeze", len(frz) > 0)) if v]
        info[name] = {"blur_frac": round(float(blur.mean()), 3), "exposure_frac": round(float(expo.mean()), 3),
                      "sharp_vs_cam": round(med_sharp / cam_ref, 2) if cam_ref else None,
                      "freeze_frames": int(sum(t - s for s, t in frz)), "why": why}
        flag |= bool(why)
        segs += [(int(s), int(t), f"freeze:{name}") for s, t in frz]
        if "blur" in why:
            segs += [(int(s), int(t), f"blur:{name}") for s, t in runs(blur) if t - s >= 2][:10]
        if "exposure" in why:
            segs += [(int(s), int(t), f"exposure:{name}") for s, t in runs(expo) if t - s >= 2][:10]
    score = max([max(v["blur_frac"], v["exposure_frac"]) for v in info.values()] or [0.0])
    return OpResult(flag, score, info, segs)


OPS = {"timing": op_timing, "static": op_static, "spike": op_spike, "gripper": op_gripper,
       "consistency": op_consistency, "sync": op_sync, "image": op_image}


# ---------------------------------------------------------------- dataset-level: near duplicates
def episode_signature(e: Episode, ctx: Context, n: int = 32) -> np.ndarray:
    parts = []
    if e.state is not None:
        s = ctx.arm_state(e) / ctx.step_scale
        idx = np.linspace(0, len(s) - 1, n)
        parts.append(np.stack([np.interp(idx, np.arange(len(s)), s[:, d]) for d in range(s.shape[1])], 1).ravel())
    for cam in sorted(e.video):
        th = e.video[cam]["thumb"].astype(np.float32)
        if len(th) == 0:                 # camera has no frames for this episode (reported by op_sync)
            parts.append(np.zeros(4 * th.shape[1] * th.shape[2], np.float32))
            continue
        pick = th[np.linspace(0, len(th) - 1, 4).astype(int)].ravel()
        parts.append(pick / 255.0 * 10)
    v = np.concatenate(parts)
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


def sig_dist(sim):
    return np.sqrt(np.maximum(2.0 - 2.0 * sim, 0.0))


def dup_threshold(sig: np.ndarray, ctx: Context) -> float:
    """Distance threshold = dup.nn_ratio x median nearest-neighbour distance among the given signatures."""
    sim = sig @ sig.T
    np.fill_diagonal(sim, -1.0)
    return float(ctx.cfg["dup.nn_ratio"] * np.median(sig_dist(sim.max(1))))


def find_duplicates(episodes: list[Episode], ctx: Context):
    sig = np.stack([episode_signature(e, ctx) for e in episodes])
    thr = dup_threshold(sig, ctx)
    dist = sig_dist(sig @ sig.T)
    lens = np.array([e.length for e in episodes])
    pairs = []
    for i in range(len(episodes)):
        for j in np.where(dist[i, i + 1:] < thr)[0] + i + 1:
            if abs(lens[i] - lens[j]) <= ctx.cfg["dup.len_tol"] * max(lens[i], lens[j]):
                pairs.append((episodes[i].index, episodes[j].index, round(float(dist[i, j]), 4)))
    return pairs, thr
