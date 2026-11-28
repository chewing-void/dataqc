"""Command line interface: dataqc scan | bench | audit | precision | annotate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cfg(path):
    return json.loads(Path(path).read_text()) if path else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dataqc", description="Physical/semantic QC for LeRobot datasets (v2.1 / v3.0).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="run all operators, write summary.json + episodes.json")
    p.add_argument("root", help="local LeRobot dataset directory")
    p.add_argument("--out", required=True)
    p.add_argument("--cache", help="directory for cached per-frame video features")
    p.add_argument("--cfg", help="JSON file overriding thresholds (see ops.DEFAULT_CFG)")
    p.add_argument("--gripper-dim", type=int, default=-1)

    p = sub.add_parser("bench", help="injection benchmark: per-operator recall on synthetic corruptions")
    p.add_argument("root")
    p.add_argument("--out", required=True)
    p.add_argument("--cache")
    p.add_argument("--cfg")
    p.add_argument("--n", type=int, default=40, help="episodes per injector x strength")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="*", help="subset of injectors")

    p = sub.add_parser("audit", help="evidence sheets + video clips + a local HTML page to label real alerts")
    p.add_argument("root")
    p.add_argument("--scan", required=True, help="output directory of `dataqc scan`")
    p.add_argument("--out", required=True)
    p.add_argument("--cache")
    p.add_argument("--per-op", type=int, default=15, help="max alerts sampled per operator")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("precision", help="per-operator precision from an exported labels.json")
    p.add_argument("items", help="items.json written by `dataqc audit`")
    p.add_argument("labels", help="labels.json exported from the audit page")

    p = sub.add_parser("annotate", help="gripper events, sub-task segments, idle segments, completion frame")
    p.add_argument("root")
    p.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "scan":
        from .scan import scan
        summary, *_ = scan(a.root, a.out, cfg=_cfg(a.cfg), cache_dir=a.cache, gripper_dim=a.gripper_dim)
        print(json.dumps({k: summary[k] for k in ("episodes", "flag_counts", "clean_episodes")}, indent=1))
    elif a.cmd == "bench":
        from .bench import run_bench
        run_bench(a.root, a.out, a.cache, a.n, a.seed, cfg=_cfg(a.cfg), injectors=a.only)
    elif a.cmd == "audit":
        from .audit import OPS_AUDITED, build, write_page
        items = build(a.root, a.scan, a.out, a.cache, per_op={op: a.per_op for op in OPS_AUDITED}, seed=a.seed,
                      prefix=Path(a.root).name.split("__")[-1] + "_")
        write_page(items, a.out, key="dataqc_audit_" + Path(a.out).name)
        print(f"{len(items)} alerts -> {Path(a.out) / 'index.html'}")
    elif a.cmd == "precision":
        from .audit import precision
        print(json.dumps(precision(a.items, a.labels), indent=1, default=str))
    elif a.cmd == "annotate":
        from .annotate import annotate_dataset
        rows, *_ = annotate_dataset(a.root, a.out)
        print(f"{len(rows)} episodes -> {Path(a.out) / 'annotations.jsonl'}")


if __name__ == "__main__":
    main()
