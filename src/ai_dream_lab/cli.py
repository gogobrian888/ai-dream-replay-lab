# -*- coding: utf-8 -*-
"""Command-line interface for ai-dream-replay-lab (SW-06)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .charts import generate_all_charts
from .model import run_full_benchmark
from .referee import audit_results


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ai-dream-lab",
        description="Reproducible simulation, referee audit, and figure generator for 'Do AI Systems Dream?' (SW-06).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run full 20-seed benchmark and save JSON results.")
    p_run.add_argument("--seeds", type=int, default=20, help="Number of canonical seeds (default: 20)")
    p_run.add_argument("--out", default="results/benchmark_results.json", help="Output JSON path")

    p_ver = sub.add_parser("verify", help="Run 12-assertion deterministic referee audit.")
    p_ver.add_argument("--results", default="results/benchmark_results.json", help="Input/output JSON path")
    p_ver.add_argument("--rerun", action="store_true", help="Re-run benchmark before auditing")

    p_ch = sub.add_parser("charts", help="Generate bilingual SVG & PNG figures from results JSON.")
    p_ch.add_argument("--results", default="results/benchmark_results.json", help="Input JSON path")
    p_ch.add_argument("--assets-dir", default="assets", help="Output directory for SVG/PNG figures")

    args = parser.parse_args()

    if args.command == "run":
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        data = run_full_benchmark(n_seeds=args.seeds)
        out_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved benchmark results -> {out_p} (sha256={data['metadata']['sha256'][:16]}...)")
    elif args.command == "verify":
        res_p = Path(args.results)
        if args.rerun or not res_p.exists():
            res_p.parent.mkdir(parents=True, exist_ok=True)
            data = run_full_benchmark(n_seeds=20)
            res_p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            data = json.loads(res_p.read_text(encoding="utf-8"))
        ok, checks = audit_results(data)
        print(f"Referee Audit: {sum(c['passed'] for c in checks)}/{len(checks)} PASSED ({'PASS' if ok else 'FAIL'})")
        for c in checks:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
        if not ok:
            raise SystemExit(1)
    elif args.command == "charts":
        files = generate_all_charts(Path(args.results), Path(args.assets_dir))
        print(f"Generated {len(files)} chart files in {args.assets_dir}/")


if __name__ == "__main__":
    main()
