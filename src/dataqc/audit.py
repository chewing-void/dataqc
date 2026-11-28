"""Manual audit of real alerts: one evidence sheet per alert + a local HTML page to label them.

Each sheet shows 8 frames of the relevant camera (around the flagged segment when there is one) and
the signal the operator reasoned on. The labeller marks every alert as real problem / false alarm /
unsure; `precision()` turns the exported labels into per-operator precision with 95% intervals.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .bench import wilson  # noqa: E402
from .ops import Context, _sync_lag  # noqa: E402
from .scan import load_episodes, resolve_cfg  # noqa: E402

QUESTION = {
    "static": "算子说：红框区间机器人静止（开头/结尾 ≥1s，中间 ≥2s）。对比第一张和最后一张红框帧：确实没动（含开头等待、结尾停住）→ 真问题；机械臂位置/视角有明显变化或夹爪在开合 → 误报。",
    "spike": "算子说：红色那一帧动作有孤立尖峰。看右侧放大图：只有 1 帧突兀跳变、前后正常 → 真问题；是正常的启动/停止边沿（如松手后动作降到 0）→ 误报。",
    "gripper": "算子说：夹爪指令 1 秒内反复开合。确实来回抖动 → 真问题；只是一次正常的抓或放 → 误报。",
    "consistency": "算子说：这条的动作和状态变化对不上。实线（实际）和虚线（动作预测）明显系统性错开或某段完全不跟随 → 真问题；大体一致 → 误报；看不清 → 不确定。",
    "sync": "算子说：该相机画面与机械臂运动有时间错位（相关性峰值不在数据集典型滞后上）。从帧序列能看出画面运动明显超前/滞后于机械臂 → 真问题；看不出 → 不确定（别硬判）。",
    "image": "算子说：红框帧有模糊/曝光异常/画面冻结。画面确实糊、过暗过曝到影响看清内容、或卡住 → 真问题；画面正常、只是夹爪手指/阴影让暗部占比偏大 → 误报。",
}


OPS_AUDITED = list(QUESTION)


def _pick_frames(n, segs, k=8, fps=15):
    """8 frames that show the first flagged segment in context: a few just before it, most inside it,
    a few just after. Frames that do not exist (segment at the start/end) go inside the segment instead
    of being filled from unrelated parts of the episode."""
    if not segs:
        return np.unique(np.linspace(0, n - 1, k).round().astype(int))
    s, t = max(0, segs[0][0]), min(n, max(segs[0][1], segs[0][0] + 1))
    if t - s <= 4:                                   # short event: consecutive frames around it
        a = int(np.clip(s - 3, 0, max(0, n - k)))
        return np.arange(a, min(n, a + k))
    gap = max(2, int(fps // 2))                      # context frames are ~0.5 s apart
    before = [i for i in (s - 2 * gap, s - gap) if i >= 0]
    after = [i for i in (t - 1 + gap, t - 1 + 2 * gap) if i < n]
    inside = np.linspace(s, t - 1, k - len(before) - len(after)).round().astype(int)
    return np.unique(np.r_[before, inside, after].astype(int))


def _cam_for(op, info, e, ctx):
    cams = list(e.video)
    short = {c.split(".")[-1]: c for c in cams}
    if op == "image":
        for k, v in info.items():
            if isinstance(v, dict) and v.get("why"):
                return short.get(k, cams[0])
    if op == "sync":
        best, bad = None, -1
        for k, v in info.items():
            if isinstance(v, dict) and v.get("lag") is not None:
                d = abs(v["lag"] - (ctx.sync_lag or {}).get(short.get(k), 0))
                if d > bad:
                    best, bad = short.get(k), d
        if best:
            return best
    return next((c for c in cams if "wrist" in c), cams[0])


def _cam_segments(res, cam):
    """Segments of this camera (image op labels them 'kind:cam'), or all segments for other ops."""
    name = cam.split(".")[-1]
    return [sg for sg in res["segments"] if ":" not in str(sg[2]) or str(sg[2]).endswith(":" + name)]


def _plot_evidence(ax, op, e, ctx, res, cam, xlim=None):
    T = np.arange(e.length)
    c = ctx.cfg
    for s, t, *_ in _cam_segments(res, cam)[:20]:
        ax.axvspan(s, max(t, s + 1), color="tab:red", alpha=0.15)
    if op == "static":
        ax.plot(T, np.maximum(ctx.motion(e), 1e-3), lw=1.2, label="robot state motion (x typical step)")
        ax.axhline(c["static.motion_thr"], color="k", ls="--", lw=0.8, label="idle threshold")
        wc = next((k for k in e.video if "wrist" in k), None)
        if wc is not None:                   # image consistency: the wrist camera moves with the arm
            f = e.video[wc]
            v = np.nan_to_num(f["diff"]) / np.maximum(f["mean"], 1.0)
            ref = np.median(np.concatenate([np.nan_to_num(x["diff"]) / np.maximum(x["mean"], 1.0)
                                            for x in [f]]))
            ax.plot(T[: len(v)], np.maximum(v / max(ref, 1e-9), 1e-3), lw=1, color="C2",
                    label="wrist camera image change (x episode median)")
        ax.set_yscale("log")
        ax.set_ylim(1e-3, None)
    elif op == "spike":
        a = ctx.arm_action(e) / ctx.act_scale
        for d in np.where(ctx.act_active)[0]:
            ax.plot(T, a[:, d], lw=0.8, label=f"a{d}")
        ax.set_ylabel("action / dataset p99 residual")
    elif op == "gripper":
        g = (e.action[:, ctx.ga] - ctx.g_lo) / max(ctx.g_hi - ctx.g_lo, 1e-6)
        ax.plot(T, g, lw=1, label="gripper cmd (normalised)")
        ax.plot(T, (e.state[:, ctx.gs] - e.state[:, ctx.gs].min()) / max(np.ptp(e.state[:, ctx.gs]), 1e-6),
                lw=1, label="gripper state (normalised)")
        for y in (c["gripper.lo"], c["gripper.hi"]):
            ax.axhline(y, color="k", ls=":", lw=0.6)
    elif op == "consistency":
        m = ctx.consist
        k0 = m["lag"]
        X, Y = ctx._design(e, k0)
        P = X @ m["models"][k0]
        d = np.argsort(-np.abs(Y).mean(0))[:3]
        t = np.arange(len(Y))
        for j, dd in enumerate(d):
            ax.plot(t, Y[:, dd] + 4 * j, lw=1, color=f"C{j}", label=f"Δstate dim{dd}")
            ax.plot(t, P[:, dd] + 4 * j, lw=1, ls="--", color=f"C{j}", label=f"predicted from action")
        ax.set_xlabel(f"row (dataset lag k={k0}); dashed = predicted, offset by 4 per dim")
    elif op == "sync":
        lag, corr, cs = _sync_lag(e, ctx, cam, full=True)
        ks = sorted(cs)
        ax.plot(ks, [cs[k] for k in ks], marker="o")
        ax.axvline((ctx.sync_lag or {}).get(cam, 0), color="k", ls="--", lw=0.8, label="dataset typical lag")
        ax.set_xlabel("lag (frames): corr(video motion_t, state motion_{t+lag})")
        ax.set_ylabel("rank correlation")
    elif op == "image":
        f = e.video[cam]
        n = len(f["mean"])
        ax.plot(T[:n], np.minimum(f["sharp"] / max(np.median(f["sharp"]), 1e-9), 3), lw=1, label="sharpness / episode median (cap 3)")
        ax.plot(T[:n], f["mean"] / 255 * 3, lw=1, label="brightness (0-255, scaled to 0-3)")
        ax.plot(T[:n], f["lo"], lw=0.8, label="frac pixels <=5")
        ax.plot(T[:n], f["hi"], lw=0.8, label="frac pixels >=250")
        ax.plot(T[:n], np.minimum(np.nan_to_num(f["diff"]) / 10, 3), lw=0.6, alpha=0.6, label="frame diff / 10")
        ax.axhline(c["image.blur_ratio"], color="C0", ls=":", lw=0.8)
        ax.axhline(c["image.dark"] / 255 * 3, color="C1", ls=":", lw=0.8)
        ax.axhline(c["image.sat_frac"], color="C2", ls=":", lw=0.8)
    if xlim is not None and op not in ("sync",):
        ax.set_xlim(*xlim)
        ax.set_title("zoom on first flagged segment", fontsize=10)
        ax.set_xlabel("")
    else:
        ax.legend(fontsize=9, loc="upper right", ncol=3)
    ax.grid(alpha=0.3)


def render_clip(src, e, segs, path, op, flag_cam=None, pad_s=1.0, target_h=240):
    """MP4 of all cameras side by side over the flagged segment (+-pad_s), or the whole episode for
    episode-level operators. Frame number overlay; red border while inside a flagged segment."""
    import av
    import cv2

    vids = {c: src.episode_frames(e.index, c, fmt="rgb24")[0] for c in e.video}
    vids = {c: v for c, v in vids.items() if len(v)}          # a camera may have no frames (broken metadata)
    cams = list(vids)
    n = min(len(v) for v in vids.values())
    if op in ("consistency", "sync") or not segs:
        a, b = 0, n
    else:
        pad = int(round(pad_s * e.fps))
        a, b = max(0, segs[0][0] - pad), min(n, max(segs[0][1], segs[0][0] + 1) + pad)
    h, w = vids[cams[0]][0].shape[:2]
    sc = max(1.0, target_h / h)
    cw, ch = int(round(w * sc / 2)) * 2, int(round(h * sc / 2)) * 2
    inside = np.zeros(n, bool)
    for s0, t0, *_ in segs:
        inside[max(0, s0):min(n, max(t0, s0 + 1))] = True
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=int(round(e.fps)))
        st.width, st.height, st.pix_fmt = cw * len(cams), ch + 28, "yuv420p"
        st.options = {"crf": "23", "preset": "veryfast", "movflags": "+faststart"}
        for i in range(a, b):
            tiles = []
            for cam in cams:
                im = cv2.resize(vids[cam][i], (cw, ch), interpolation=cv2.INTER_CUBIC)
                if inside[i] and (flag_cam is None or cam == flag_cam):
                    cv2.rectangle(im, (2, 2), (cw - 3, ch - 3), (220, 30, 30), 5)
                tiles.append(im)
            img = np.concatenate([np.full((28, cw * len(cams), 3), 255, np.uint8), np.concatenate(tiles, 1)], 0)
            txt = f"t={i}/{n - 1}   {i / e.fps:5.2f}s" + ("   FLAGGED" if inside[i] else "")
            cv2.putText(img, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0) if inside[i] else (0, 0, 0), 1, cv2.LINE_AA)
            for x, cam in enumerate(cams):
                lab = cam.split(".")[-1][:22]
                tw = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
                cv2.putText(img, lab, (x * cw + cw - tw - 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (90, 90, 90), 1, cv2.LINE_AA)
            for pk in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)
    return a, b


def build(root, scan_dir, out_dir, cache_dir=None, per_op=None, seed=0, prefix=""):
    """Render evidence sheets for flagged episodes. per_op: {op: max alerts} (None = all)."""
    src, eps = load_episodes(root, cache_dir=cache_dir)
    ctx = Context(eps, resolve_cfg(root))
    by = {e.index: e for e in eps}
    rows = json.loads((Path(scan_dir) / "episodes.json").read_text())
    out = Path(out_dir)
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    items = []
    for op in QUESTION:
        flagged = [r for r in rows if op in r["flags"]]
        if per_op and op in per_op and len(flagged) > per_op[op]:
            flagged = [flagged[i] for i in sorted(rng.choice(len(flagged), per_op[op], replace=False))]
        elif per_op and op not in per_op:
            continue
        for r in flagged:
            e = by[r["episode"]]
            res = r["ops"][op]
            cam = _cam_for(op, res["info"], e, ctx)
            frames, _ = src.episode_frames(e.index, cam, fmt="rgb24")
            if not frames:                                     # flagged camera has no frames: show another one
                cam = next(c for c in e.video if len(src.episode_frames(e.index, c)[0]))
                frames, _ = src.episode_frames(e.index, cam, fmt="rgb24")
            pick = _pick_frames(len(frames), _cam_segments(res, cam), fps=int(e.fps))
            # frames in 2 rows of 4 so each is shown at >= its native resolution
            h, w = frames[0].shape[:2]
            row_h = 16 / 4 * h / w + 0.45            # frame height (inches) + title
            fig = plt.figure(figsize=(16, 2 * row_h + 5.2))
            gs = fig.add_gridspec(3, 8, height_ratios=[row_h, row_h, 5.2])
            for j, i in enumerate(pick):
                ax = fig.add_subplot(gs[j // 4, 2 * (j % 4): 2 * (j % 4) + 2])
                ax.imshow(frames[i], interpolation="lanczos")
                inseg = any(s <= i < max(t, s + 1) for s, t, *_ in _cam_segments(res, cam))
                dlt = "" if j == 0 else f"  Δ={np.abs(frames[i].astype(np.float32) - frames[pick[j - 1]]).mean():.1f}"
                ax.set_title(f"t={i}" + ("  (flagged)" if inseg else "") + dlt, fontsize=11,
                             color="tab:red" if inseg else "k")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("tab:red" if inseg else "0.8"); sp.set_linewidth(3 if inseg else 0.5)
            segs = _cam_segments(res, cam)
            if segs and op not in ("sync", "consistency"):
                s0, t0 = segs[0][0], max(segs[0][1], segs[0][0] + 1)
                pad = max(10, int(e.fps))
                _plot_evidence(fig.add_subplot(gs[2, :5]), op, e, ctx, res, cam)
                _plot_evidence(fig.add_subplot(gs[2, 5:]), op, e, ctx, res, cam, xlim=(s0 - pad, t0 + pad))
            else:
                _plot_evidence(fig.add_subplot(gs[2, :]), op, e, ctx, res, cam)
            fig.suptitle(f"{Path(root).name}  ep {e.index}  [{op}]  cam={cam.split('.')[-1]}  len={e.length}  "
                         f"task={e.task[:60]}", fontsize=13)
            fig.tight_layout()
            name = f"{prefix}{op}_ep{e.index}.jpg"
            fig.savefig(out / "img" / name, dpi=120, pil_kwargs={"quality": 90})
            plt.close(fig)
            (out / "clip").mkdir(exist_ok=True)
            clip = f"{prefix}{op}_ep{e.index}.mp4"
            a, b = render_clip(src, e, _cam_segments(res, cam), out / "clip" / clip, op,
                               flag_cam=cam if op == "image" else None)
            items.append({"id": f"{prefix}{op}_ep{e.index}", "dataset": Path(root).name, "op": op,
                          "episode": e.index, "img": f"img/{name}", "clip": f"clip/{clip}",
                          "clip_range": [a, b], "info": res["info"],
                          "segments": res["segments"][:10], "question": QUESTION[op]})
    return items


def write_page(items, out_dir, key="dataqc_audit_labels"):
    out = Path(out_dir)
    (out / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False, default=str))
    cards = []
    for it in items:
        info = html.escape(json.dumps(it["info"], ensure_ascii=False, default=str))
        cards.append(f'''<div class="card" data-id="{it['id']}"><h3>{html.escape(it['id'])} <small>{it['dataset']}</small></h3>
<p class="q">{html.escape(it['question'])}</p>
<video src="{it.get('clip', '')}" controls loop muted playsinline preload="metadata"></video>
<p class="hint">视频：所有相机并排，播放帧 {it.get('clip_range', ['?', '?'])[0]}–{it.get('clip_range', ['?', '?'])[1]}，红框/FLAGGED = 告警区间。下面是证据曲线。</p>
<img src="{it['img']}" loading="lazy"><pre>{info}</pre>
<div class="btns"><button data-v="tp">真问题</button><button data-v="fp">误报</button><button data-v="unsure">不确定</button>
<input placeholder="备注（可选）"></div></div>''')
    page = f'''<!doctype html><html><head><meta charset="utf-8"><title>dataqc audit</title><style>
body{{font-family:sans-serif;max-width:1200px;margin:auto;padding:16px;background:#fafafa}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:16px 0}}
.card.tp{{border-left:6px solid #c33}}.card.fp{{border-left:6px solid #3a3}}.card.unsure{{border-left:6px solid #aa3}}
img,video{{width:100%}} video{{background:#000}} .hint{{font-size:12px;color:#777;margin:2px 0 10px}} pre{{font-size:11px;white-space:pre-wrap;color:#555}} .q{{font-weight:bold}}
button{{padding:6px 14px;margin-right:6px}} button.on{{background:#333;color:#fff}} input{{width:40%}}
#bar{{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd}}</style></head><body>
<div id="bar"><b>dataqc 告警抽检</b> — <span id="cnt"></span> <button id="exp">导出 labels.json</button>
 播放速度 <select id="spd"><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option></select></div>
{''.join(cards)}
<script>
const K="{key}";let L={{}};try{{L=JSON.parse(localStorage.getItem(K)||"{{}}")}}catch(e){{}}
function save(){{try{{localStorage.setItem(K,JSON.stringify(L))}}catch(e){{}};paint()}}
function paint(){{let n=0;document.querySelectorAll(".card").forEach(c=>{{const l=L[c.dataset.id]||{{}};
c.className="card "+(l.v||"");c.querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v===l.v));
const i=c.querySelector("input");if(document.activeElement!==i)i.value=l.note||"";if(l.v)n++}});
document.getElementById("cnt").textContent=n+" / "+document.querySelectorAll(".card").length+" 已标注"}}
document.querySelectorAll(".card").forEach(c=>{{const id=c.dataset.id;
c.querySelectorAll("button").forEach(b=>b.onclick=()=>{{L[id]={{...(L[id]||{{}}),v:b.dataset.v}};save()}});
c.querySelector("input").oninput=e=>{{L[id]={{...(L[id]||{{}}),note:e.target.value}};save()}}}});
document.getElementById("exp").onclick=()=>{{const a=document.createElement("a");
a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{{type:"application/json"}}));a.download="labels.json";a.click()}};
const spd=document.getElementById("spd");
function rate(){{document.querySelectorAll("video").forEach(v=>v.playbackRate=+spd.value)}}
spd.onchange=rate;
const io=new IntersectionObserver(es=>es.forEach(x=>{{if(x.isIntersecting){{x.target.playbackRate=+spd.value;x.target.play().catch(()=>{{}})}}else x.target.pause()}}),{{threshold:0.5}});
document.querySelectorAll("video").forEach(v=>io.observe(v));
paint();
</script></body></html>'''
    (out / "index.html").write_text(page)


def precision(items_path, labels_path):
    items = {it["id"]: it for it in json.loads(Path(items_path).read_text())}
    labels = json.loads(Path(labels_path).read_text())
    out = {}
    for iid, it in items.items():
        key = (it["dataset"], it["op"])
        d = out.setdefault(key, {"tp": 0, "fp": 0, "unsure": 0, "unlabelled": 0})
        d[labels.get(iid, {}).get("v", "unlabelled")] += 1
    for d in out.values():
        n = d["tp"] + d["fp"]
        d["precision"] = round(d["tp"] / n, 3) if n else None
        d["ci95"] = wilson(d["tp"], n)
    return {f"{a}/{b}": v for (a, b), v in out.items()}


if __name__ == "__main__":
    out = "out/audit"
    items = build("data/lerobot__droid_100", "out/droid_100", out, "cache/droid_100", prefix="droid_")
    items += build("data/lerobot__berkeley_cable_routing", "out/cable_routing", out, "cache/cable_routing",
                   per_op={"consistency": 12, "sync": 12}, prefix="cable_")
    write_page(items, out)
    print(len(items), "alerts ->", out)
