"""Synthetic corruptions with known ground truth, used to measure each operator's recall.

Tabular corruptions edit the Episode arrays directly. Image corruptions edit decoded raw frames
and recompute features with the same code path as real data (features.frame_features).
Each injector: (episode, ctx, strength, rng, frames=None) -> corrupted Episode.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dataset import Episode
from .features import frame_features


def _take(e: Episode, keep: np.ndarray) -> Episode:
    """Keep the given frame indices in every per-frame array (data and video)."""
    out = e.copy()
    out.state = None if e.state is None else e.state[keep]
    out.action = None if e.action is None else e.action[keep]
    out.frame_index = np.arange(len(keep))
    out.ts = e.ts[keep]
    for cam, f in out.video.items():
        k = keep[keep < len(f["lap"])]
        out.video[cam] = {n: v[k] for n, v in f.items()}
        # diff[i] must refer to the previous *kept* frame. Contiguous frames keep the original value;
        # a repeated frame has zero motion; across a gap, motion energy adds up (upper bound, same scale).
        d, orig = out.video[cam]["diff"], np.nan_to_num(f["diff"])
        for i in range(1, len(k)):
            if k[i] == k[i - 1]:
                d[i] = 0.0
            elif k[i] != k[i - 1] + 1:
                lo_, hi_ = sorted((k[i - 1], k[i]))
                d[i] = orig[lo_ + 1:hi_ + 1].sum()
    return out


def drop_frames(e, ctx, n, rng, frames=None):
    """Drop n interior frames (data and video) but keep original timestamps -> gaps."""
    idx = rng.choice(np.arange(2, e.length - 2), size=int(n), replace=False)
    keep = np.setdiff1d(np.arange(e.length), idx)
    out = _take(e, keep)
    out.frame_index = e.frame_index[keep]            # recorders usually keep the original index
    return out


def ts_jitter(e, ctx, frac, rng, frames=None):
    """Shift 5 random timestamps by +-frac of a period (clock jitter, no frame lost)."""
    out = e.copy()
    i = rng.choice(np.arange(1, e.length - 1), size=5, replace=False)
    out.ts[i] += rng.choice([-1, 1], size=5) * frac / e.fps
    return out


def insert_idle(e, ctx, seconds, rng, frames=None):
    """Insert a pause of `seconds` in the middle: robot holds still, commands go to zero."""
    n = int(round(seconds * e.fps))
    t = int(rng.integers(e.length // 4, 3 * e.length // 4))
    keep = np.concatenate([np.arange(t), np.full(n, t), np.arange(t, e.length)])
    out = _take(e, keep)
    if out.action is not None:
        ga = ctx.ga % out.action.shape[1]
        arm = [d for d in range(out.action.shape[1]) if d != ga]
        out.action[t:t + n][:, arm] = 0.0
    out.ts = np.arange(len(keep)) / e.fps
    for f in out.video.values():
        f["diff"][t:t + n] = 0.0
    return out


def action_spike(e, ctx, mag, rng, frames=None):
    """Add 3 single-frame impulses of mag x (dataset p99 residual) to one arm action dimension."""
    out = e.copy()
    ga = ctx.ga % e.action.shape[1]
    arm = [d for d in range(e.action.shape[1]) if d != ga]
    for t in rng.choice(np.arange(3, e.length - 3), size=3, replace=False):
        j = int(rng.choice(np.where(ctx.act_active)[0]))    # only dimensions that actually vary
        out.action[t, arm[j]] += rng.choice([-1, 1]) * mag * ctx.act_scale[j]
    return out


def gripper_chatter(e, ctx, n, rng, frames=None):
    """Toggle the gripper command n times within one second."""
    out = e.copy()
    ga = ctx.ga % e.action.shape[1]
    w = int(e.fps)
    t = int(rng.integers(1, e.length - w - 1))
    cur = out.action[t, ga]
    hi, lo = ctx.g_hi, ctx.g_lo
    flip = np.linspace(t, t + w - 1, int(n) + 1).astype(int)
    for i in range(int(n)):
        cur = lo if (cur - lo) > (hi - cur) else hi
        out.action[flip[i]:flip[i + 1], ga] = cur
    return out


def action_shift(e, ctx, k, rng, frames=None):
    """Misalign actions and states by k frames, random direction (action[t] := action[t +- k])."""
    out = e.copy()
    k = int(k)
    if rng.random() < 0.5:
        out.action = np.concatenate([e.action[k:], np.repeat(e.action[-1:], k, 0)])
    else:
        out.action = np.concatenate([np.repeat(e.action[:1], k, 0), e.action[:-k]])
    return out


def video_offset(e, ctx, k, rng, frames=None):
    """Delay every camera stream by k frames relative to the robot state."""
    out = e.copy()
    k = int(k)
    for cam, f in out.video.items():
        out.video[cam] = {n: (np.concatenate([np.repeat(v[:1], k, 0), v[:-k]]) if n != "t" else v)
                          for n, v in f.items()}
        out.video[cam]["diff"][:k] = 0.0
    return out


def _image(e, ctx, frames, cam, fn, frac, rng):
    """Apply fn to a contiguous window covering `frac` of the episode, recompute features."""
    out = e.copy()
    n = len(frames)
    w = max(1, int(frac * n))
    s = int(rng.integers(0, max(1, n - w)))
    new = [fn(f, i - s) if s <= i < s + w else f for i, f in enumerate(frames)]
    out.video[cam] = frame_features(new, e.video[cam]["t"][: len(new)])
    return out


def blur(e, ctx, sigma, rng, frames=None, cam=None):
    return _image(e, ctx, frames, cam, lambda f, i: cv2.GaussianBlur(f, (0, 0), sigma), 0.3, rng)


def exposure(e, ctx, gain, rng, frames=None, cam=None):
    return _image(e, ctx, frames, cam,
                  lambda f, i: np.clip(f.astype(np.float32) * gain, 0, 255).astype(np.uint8), 0.3, rng)


def freeze(e, ctx, seconds, rng, frames=None, cam=None):
    """Camera stalls: one frame repeated for `seconds` while the robot keeps moving."""
    n = int(round(seconds * e.fps))
    moving = np.where(ctx.motion(e) >= ctx.cfg["static.motion_thr"])[0]
    moving = moving[(moving > 0) & (moving < len(frames) - n)]
    s = int(rng.choice(moving)) if len(moving) else 1
    new = [frames[s] if s <= i < s + n else f for i, f in enumerate(frames)]
    out = e.copy()
    out.video[cam] = frame_features(new, e.video[cam]["t"][: len(new)])
    return out


def duplicate(e, ctx, noise, rng, frames=None):
    """Near-copy of an episode: state noise of `noise` x typical step, same video."""
    out = e.copy()
    out.index = -1 - e.index
    out.state = e.state + rng.normal(size=e.state.shape) * noise * np.r_[ctx.step_scale, 0.0][: e.state.shape[1]]
    return out


# name -> (function, target operator, strengths, needs raw frames)
INJECTORS = {
    "drop_frames":     (drop_frames, "timing", [1, 3, 10], False),
    "ts_jitter":       (ts_jitter, "timing", [0.1, 0.3, 0.6], False),
    "idle":            (insert_idle, "static", [1.0, 2.0, 4.0], False),
    "action_spike":    (action_spike, "spike", [2.0, 4.0, 8.0], False),
    "gripper_chatter": (gripper_chatter, "gripper", [2, 4, 6], False),
    "action_shift":    (action_shift, "consistency", [1, 2, 4], False),
    "video_offset":    (video_offset, "sync", [1, 2, 4], False),
    "blur":            (blur, "image", [1.0, 2.0, 4.0], True),
    "exposure":        (exposure, "image", [0.5, 0.25, 0.1], True),
    "freeze":          (freeze, "image", [0.3, 0.6, 1.2], True),
    "duplicate":       (duplicate, "duplicate", [0.01, 0.1, 0.5], False),
}
