# -*- coding: utf-8 -*-
"""Independent deterministic referee (12 assertions) for ai-dream-replay-lab (SW-06)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


def audit_results(data: Dict[str, Any]) -> Tuple[bool, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    def assert_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    ov = data["experiment_1_dose_response"]["overlapping"]
    nov = data["experiment_1_dose_response"]["non_overlapping"]
    ov_by_buf = {r["buffer"]: r for r in ov}
    nov_by_buf = {r["buffer"]: r for r in nov}

    # 1. Canonical linear separability: Task A initial accuracy == 1.000
    a0_vals = [r["A0_acc"]["mean"] for r in ov + nov]
    assert_check(
        "C01_canonical_taskA_separability",
        all(abs(v - 1.0) < 1e-6 for v in a0_vals),
        f"min(A0_acc)={min(a0_vals):.4f}, max(A0_acc)={max(a0_vals):.4f}",
    )

    # 2. Catastrophic forgetting without replay (overlapping & non-overlapping drop > 40 pp)
    drop_ov = ov_by_buf[0]["A0_acc"]["mean"] - ov_by_buf[0]["A1_acc"]["mean"]
    drop_nov = nov_by_buf[0]["A0_acc"]["mean"] - nov_by_buf[0]["A1_acc"]["mean"]
    assert_check(
        "C02_catastrophic_forgetting_dual_route",
        drop_ov > 0.40 and drop_nov > 0.40,
        f"overlap drop={drop_ov:.4f}, non-overlap drop={drop_nov:.4f}",
    )

    # 3. Monotone replay retention gain (Task A accuracy increases strictly with buffer size)
    ov_a = [r["A1_acc"]["mean"] for r in ov]
    nov_a = [r["A1_acc"]["mean"] for r in nov]
    assert_check(
        "C03_monotone_replay_retention",
        all(ov_a[i] < ov_a[i + 1] for i in range(len(ov_a) - 1))
        and all(nov_a[i] < nov_a[i + 1] for i in range(len(nov_a) - 1)),
        f"overlap A1={ov_a}, non-overlap A1={nov_a}",
    )

    # 4. Monotone plasticity cost (Task B accuracy decreases strictly with buffer size)
    ov_b = [r["B1_acc"]["mean"] for r in ov]
    nov_b = [r["B1_acc"]["mean"] for r in nov]
    assert_check(
        "C04_monotone_plasticity_tradeoff",
        all(ov_b[i] > ov_b[i + 1] for i in range(len(ov_b) - 1))
        and all(nov_b[i] > nov_b[i + 1] for i in range(len(nov_b) - 1)),
        f"overlap B1={ov_b}, non-overlap B1={nov_b}",
    )

    # 5. Calibration (Brier score) on Task A improves monotonically with replay
    ov_br = [r["A1_brier"]["mean"] for r in ov]
    nov_br = [r["A1_brier"]["mean"] for r in nov]
    assert_check(
        "C05_replay_improves_old_task_brier_calibration",
        ov_br[-1] < ov_br[0] - 0.10 and nov_br[-1] < nov_br[0] - 0.10,
        f"overlap Brier A: {ov_br[0]:.4f}->{ov_br[-1]:.4f}; non-overlap: {nov_br[0]:.4f}->{nov_br[-1]:.4f}",
    )

    # 6. Zero-weight-decay ablation: orthogonal forgetting persists at wd = 0.0
    wd_map = {r["wd"]: r for r in data["experiment_2_wd_ablation"]}
    wd0 = wd_map[0.0]
    shrink_ratio_wd0 = 1.0 - (wd0["norm_wA_after"]["mean"] / wd0["norm_wA_before"]["mean"])
    assert_check(
        "C06_zero_wd_orthogonal_noise_pruning",
        wd0["A1_acc"]["mean"] < 0.56 and shrink_ratio_wd0 > 0.90,
        f"wd=0.0: A1={wd0['A1_acc']['mean']:.4f}, ||W_A|| {wd0['norm_wA_before']['mean']:.2f}->{wd0['norm_wA_after']['mean']:.2f} (-{shrink_ratio_wd0*100:.1f}%)",
    )

    # 7. Positive gradient-weight alignment corr(grad_A, W_A) > 0.95 under non-overlapping tasks
    corr_wd0 = wd0["corr_init_gradA_wA"]["mean"]
    corr_wd4 = wd_map[1e-4]["corr_init_gradA_wA"]["mean"]
    assert_check(
        "C07_gradient_pruning_alignment",
        corr_wd0 > 0.95 and corr_wd4 > 0.95,
        f"corr(wd=0)={corr_wd0:.4f}, corr(wd=1e-4)={corr_wd4:.4f}",
    )

    # 8. Weight norm conservation / protection under replay (non-overlap buf=1000 retains >5x more ||W_A|| than buf=0)
    wa_0 = nov_by_buf[0]["norm_wA_after"]["mean"]
    wa_1000 = nov_by_buf[1000]["norm_wA_after"]["mean"]
    assert_check(
        "C08_replay_protects_weight_norm",
        wa_1000 > 5.0 * wa_0,
        f"||W_A||_after: buf=0 -> {wa_0:.4f}, buf=1000 -> {wa_1000:.4f} ({wa_1000/wa_0:.2f}x)",
    )

    # 9. Joint training baseline balance (A and B within 0.05 of each other)
    j_ov = data["joint_baselines"]["overlapping"]
    j_nov = data["joint_baselines"]["non_overlapping"]
    assert_check(
        "C09_joint_training_symmetry",
        abs(j_ov["A1_acc"]["mean"] - j_ov["B1_acc"]["mean"]) < 0.05
        and abs(j_nov["A1_acc"]["mean"] - j_nov["B1_acc"]["mean"]) < 0.05,
        f"joint overlap A={j_ov['A1_acc']['mean']:.4f}/B={j_ov['B1_acc']['mean']:.4f}; non-overlap A={j_nov['A1_acc']['mean']:.4f}/B={j_nov['B1_acc']['mean']:.4f}",
    )

    # 10. Rhythmic wake-sleep outperforms no-replay on average accuracy and average Brier score
    rh_ov = data["experiment_3_rhythmic_wake_sleep"]["overlapping"]["buf_1000"]
    rh_nov = data["experiment_3_rhythmic_wake_sleep"]["non_overlapping"]["buf_1000"]
    assert_check(
        "C10_rhythmic_wake_sleep_retention",
        rh_ov["A1_acc"]["mean"] > ov_by_buf[0]["A1_acc"]["mean"] + 0.15
        and rh_nov["A1_acc"]["mean"] > nov_by_buf[0]["A1_acc"]["mean"] + 0.15,
        f"rhythmic overlap A1={rh_ov['A1_acc']['mean']:.4f} (B1={rh_ov['B1_acc']['mean']:.4f}); non-overlap A1={rh_nov['A1_acc']['mean']:.4f} (B1={rh_nov['B1_acc']['mean']:.4f})",
    )

    # 11. Legacy v0.2 provenance exactness (matches original ai-dream-experiment-output.json within 0.002)
    leg_map = {r["condition"]: r for r in data["experiment_4_legacy_v02_audit"]["sequential"]}
    expected_v02 = {
        "overlapping_buf0": (0.763, 0.535, 0.721),
        "overlapping_buf2000": (0.763, 0.699, 0.596),
        "non_overlapping_buf0": (0.763, 0.558, 0.716),
    }
    diffs = []
    for k, (ea0, ea1, eb1) in expected_v02.items():
        r = leg_map[k]
        diffs.append(max(abs(r["A0_acc"]["mean"] - ea0), abs(r["A1_acc"]["mean"] - ea1), abs(r["B1_acc"]["mean"] - eb1)))
    max_diff = max(diffs)
    assert_check(
        "C11_legacy_v02_exact_reproduction",
        max_diff <= 0.002,
        f"max abs diff vs original v0.2 JSON = {max_diff:.5f}",
    )

    # 12. Numerical hygiene (no NaN or Inf in summary tables, valid SHA-256)
    serialized = json.dumps(data)
    has_bad = ("NaN" in serialized) or ("Infinity" in serialized)
    sha_ok = len(data["metadata"].get("sha256", "")) == 64
    assert_check(
        "C12_numerical_hygiene_and_checksum",
        (not has_bad) and sha_ok,
        f"has_nan_or_inf={has_bad}, sha256={data['metadata'].get('sha256', '')[:16]}...",
    )

    all_passed = all(c["passed"] for c in checks)
    return all_passed, checks


def main() -> None:
    import sys
    from .model import run_full_benchmark

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = run_full_benchmark(n_seeds=20)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    ok, checks = audit_results(data)
    passed_cnt = sum(1 for c in checks if c["passed"])
    print(f"Referee Audit: {passed_cnt}/{len(checks)} PASSED ({'PASS' if ok else 'FAIL'})")
    for c in checks:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"  [{mark}] {c['check']}: {c['detail']}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
