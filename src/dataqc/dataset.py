"""Lightweight LeRobot dataset reader (v2.1 and v3.0) that does not depend on the lerobot package.

Only what QC needs is loaded: per-frame tabular data (timestamp, state, action, ...) and,
on request, per-frame video features computed in a single sequential decode pass per video file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Episode:
    index: int
    fps: float
    ts: np.ndarray                      # (T,) seconds
    frame_index: np.ndarray             # (T,)
    state: np.ndarray | None            # (T, Ds)
    action: np.ndarray | None           # (T, Da)
    task: str = ""
    video: dict = field(default_factory=dict)   # cam -> dict of per-frame features (see features.py)
    extra: dict = field(default_factory=dict)   # other columns, e.g. next.reward / success flags

    @property
    def length(self) -> int:
        return len(self.ts)

    def copy(self) -> "Episode":
        return Episode(self.index, self.fps, self.ts.copy(), self.frame_index.copy(),
                       None if self.state is None else self.state.copy(),
                       None if self.action is None else self.action.copy(), self.task,
                       {c: {k: v.copy() for k, v in f.items()} for c, f in self.video.items()},
                       dict(self.extra))


def _stack(col) -> np.ndarray:
    return np.stack([np.asarray(x, dtype=np.float64).reshape(-1) for x in col])


class LeRobotSource:
    def __init__(self, root: str | Path, state_key: str = "observation.state", action_key: str = "action"):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.version = self.info["codebase_version"]
        self.fps = float(self.info["fps"])
        feats = self.info["features"]
        self.video_keys = [k for k, v in feats.items() if v.get("dtype") == "video"]
        self.state_key = state_key if state_key in feats else None
        self.action_key = action_key if action_key in feats else None
        self.v3 = self.version.startswith("v3")
        self.episodes_meta = self._load_episode_meta()
        self.tasks = self._load_tasks()
        self._data = None

    # ---------- metadata ----------
    def _load_episode_meta(self) -> pd.DataFrame:
        if self.v3:
            files = sorted((self.root / "meta" / "episodes").rglob("*.parquet"))
            return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        rows = [json.loads(l) for l in (self.root / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
        return pd.DataFrame(rows)

    def _load_tasks(self) -> dict:
        p = self.root / "meta" / "tasks.parquet"
        if p.exists():
            t = pd.read_parquet(p)
            if "task_index" in t.columns:
                name = t.index if "task" not in t.columns else t["task"]
                return dict(zip(t["task_index"], name))
        p = self.root / "meta" / "tasks.jsonl"
        if p.exists():
            return {d["task_index"]: d["task"] for d in map(json.loads, p.read_text().splitlines()) if d}
        return {}

    @property
    def num_episodes(self) -> int:
        return len(self.episodes_meta)

    # ---------- tabular data ----------
    def _data_df(self) -> pd.DataFrame:
        if self._data is None:
            files = self.data_files()
            self._data = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
            dup = self._data.duplicated(["episode_index", "frame_index"])
            if dup.any():   # defensive: never silently double-count rows
                raise ValueError(f"{int(dup.sum())} duplicated (episode_index, frame_index) rows in {len(files)} data files")
        return self._data

    def data_files(self) -> list[Path]:
        """Data files matching info.json's data_path template only. Hub repos converted to v3 can still
        contain the old v2.1 per-episode parquet files; globbing *.parquet would read rows twice."""
        import re
        pat = re.sub(r"\{[^}]*\}", "*", self.info["data_path"])
        files = sorted(self.root.glob(pat))
        stray = sorted(set((self.root / "data").rglob("*.parquet")) - set(files))
        self.stray_data_files = [str(f.relative_to(self.root)) for f in stray]
        return files

    def episodes(self, indices=None, with_video=False, video_cache=None):
        df = self._data_df()
        groups = dict(tuple(df.groupby("episode_index", sort=True)))
        vid = video_cache if video_cache is not None else (self.video_features() if with_video else {})
        for ei in (indices if indices is not None else sorted(groups)):
            g = groups[ei].sort_values("frame_index")
            extra = {c: g[c].to_numpy() for c in g.columns
                     if c.startswith("next.") or c in ("is_episode_successful",)}
            ti = int(g["task_index"].iloc[0]) if "task_index" in g.columns else -1
            yield Episode(
                index=int(ei), fps=self.fps,
                ts=g["timestamp"].to_numpy(np.float64), frame_index=g["frame_index"].to_numpy(),
                state=_stack(g[self.state_key]) if self.state_key else None,
                action=_stack(g[self.action_key]) if self.action_key else None,
                task=str(self.tasks.get(ti, "")),
                video={cam: v[int(ei)] for cam, v in vid.items() if int(ei) in v},
                extra=extra,
            )

    # ---------- video ----------
    def video_segments(self, cam: str):
        """Yield (video_path, [(episode_index, from_ts, to_ts), ...]) per video file."""
        m = self.episodes_meta
        if self.v3:
            ck, fk = f"videos/{cam}/chunk_index", f"videos/{cam}/file_index"
            fr, to = f"videos/{cam}/from_timestamp", f"videos/{cam}/to_timestamp"
            for (c, f), g in m.groupby([ck, fk]):
                path = self.root / self.info["video_path"].format(video_key=cam, chunk_index=int(c), file_index=int(f))
                yield path, [(int(r.episode_index), float(r[fr]), float(r[to])) for _, r in g.iterrows()]
        else:
            cs = self.info.get("chunks_size", 1000)
            for _, r in m.iterrows():
                ei = int(r["episode_index"])
                path = self.root / self.info["video_path"].format(
                    episode_chunk=ei // cs, video_key=cam, episode_index=ei)
                yield path, [(ei, 0.0, float(r["length"]) / self.fps)]

    def episode_frames(self, episode_index: int, cam: str, fmt: str = "gray"):
        """Raw grayscale frames of one episode for one camera (used by corruption injection)."""
        from .features import decode_gray

        for path, segs in self.video_segments(cam):
            for ei, t0, t1 in segs:
                if ei == episode_index:
                    frames, times = decode_gray(path, t0 - 0.5 / self.fps, t1 - 0.5 / self.fps, fmt)
                    return frames, times - t0
        raise KeyError(episode_index)

    def video_features(self, cams=None, cache_dir: str | Path | None = None, progress=True):
        """cam -> {episode_index -> feature dict}. Cached as .npz per camera."""
        from .features import FEATURE_KEYS, decode_video_features

        out = {}
        for cam in cams or self.video_keys:
            cache = Path(cache_dir) / f"{cam}.npz" if cache_dir else None
            if cache and cache.exists():
                z = np.load(cache, allow_pickle=True)
                feats = z["feats"].item()
                if all(set(FEATURE_KEYS) <= set(f) for f in feats.values()):
                    out[cam] = feats
                    continue                        # otherwise the cache predates a feature: rebuild
            feats = {}
            for path, segs in self.video_segments(cam):
                feats.update(decode_video_features(path, segs, self.fps, progress=progress))
            out[cam] = feats
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, feats=np.array(feats, dtype=object))
        return out
