"""Per-frame image features, computed once per video in a single decode pass.

Every image operator works on these arrays, so corruptions injected on raw frames
(blur, freeze, exposure) go through exactly the same code path as real data.
"""
from __future__ import annotations

import av
import cv2
import numpy as np

THUMB = 16
FEATURE_KEYS = ("lap", "sharp", "mean", "hi", "lo", "diff", "thumb", "t")


def frame_features(frames, times=None) -> dict:
    """frames: iterable of uint8 grayscale images (H, W). Returns dict of per-frame arrays."""
    lap, sharp, mean, hi, lo, diff, thumbs = [], [], [], [], [], [], []
    prev = None
    for f in frames:
        lap.append(cv2.Laplacian(f, cv2.CV_64F).var())          # sharpness: low = blurry
        sharp.append(lap[-1] / (float(f.var()) + 1.0))         # contrast-normalised: invariant to exposure gain
        mean.append(float(f.mean()))
        hi.append(float((f >= 250).mean()))                      # over-exposed fraction
        lo.append(float((f <= 5).mean()))                        # under-exposed fraction
        small = cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        diff.append(np.nan if prev is None else float(np.abs(small - prev).mean()))   # motion energy
        prev = small
        thumbs.append(cv2.resize(f, (THUMB, THUMB), interpolation=cv2.INTER_AREA))
    n = len(lap)
    return {
        "lap": np.asarray(lap), "sharp": np.asarray(sharp), "mean": np.asarray(mean), "hi": np.asarray(hi), "lo": np.asarray(lo),
        "diff": np.asarray(diff), "thumb": np.asarray(thumbs, dtype=np.uint8).reshape(n, THUMB, THUMB),
        "t": np.asarray(times if times is not None else np.arange(n), dtype=np.float64),
    }


def decode_gray(path, start=None, end=None, fmt="gray"):
    """Decode a video (or a [start, end) time window of it) into frames (grayscale by default) + times."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        if start:
            c.seek(int(start / s.time_base), stream=s, backward=True)
        frames, times = [], []
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base) if fr.pts is not None else float(fr.time)
            if start is not None and t < start - 1e-3:
                continue
            if end is not None and t >= end - 1e-3:
                break
            frames.append(fr.to_ndarray(format=fmt))
            times.append(t)
    return frames, np.asarray(times)


def decode_video_features(path, segments, fps, progress=False) -> dict:
    """segments: [(episode_index, from_ts, to_ts)] inside this file. Returns {episode: features}."""
    segs = sorted(segments, key=lambda x: x[1])
    half = 0.5 / fps
    out, frames, times, j = {}, [], [], 0

    def flush():
        # features are computed as soon as an episode is complete, so memory stays bounded
        nonlocal frames, times
        out[segs[j][0]] = frame_features(frames, times)
        frames, times = [], []

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        it = c.decode(s)
        if progress:
            from tqdm import tqdm
            it = tqdm(it, total=s.frames or None, leave=False, desc=f"decode {path.name}")
        for fr in it:
            t = float(fr.pts * s.time_base) if fr.pts is not None else float(fr.time)
            while j < len(segs) and t >= segs[j][2] - half:
                flush()
                j += 1
            if j >= len(segs):
                break
            if t < segs[j][1] - half:
                continue
            frames.append(fr.to_ndarray(format="gray"))
            times.append(t - segs[j][1])
    while j < len(segs):          # episodes at the end of the file (or with no frames at all)
        flush()
        j += 1
    return out
