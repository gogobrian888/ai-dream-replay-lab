# -*- coding: utf-8 -*-
"""Core sequential-learning, sleep-like replay, and forgetting-mechanism engine.

Companions the dual-edition Zenodo Working Papers:
  "Do AI Systems Dream? A Three-Layer Analysis of Sleep-like Replay Algorithms,
   from Wake-Sleep and Experience Replay to Sleep-Time Compute and Calibration"
by Cheng-An Chen (ORCID: 0009-0001-7776-8742).

Zero external dependencies beyond NumPy (standard scientific Python).
Implements:
  1. Canonical Bernoulli Logistic Regression (y in {0, 1}) sequential learning
     across overlapping and non-overlapping feature subspaces, with replay dose
     sweeps (buffer in {0, 100, 250, 500, 1000, 1500, 2000}) and calibration
     diagnostics (Brier Score and Expected Calibration Error, ECE).
  2. Dual-route forgetting diagnostics: epoch-by-epoch ||W_A||, ||W_B||,
     cosine similarity cos(W_A, w_A*), and gradient-weight alignment
     corr(grad_A, W_A), plus a zero-weight-decay ablation (wd = 0.0 vs 1e-4
     vs 1e-2) proving orthogonal-feature pruning arises from cross-entropy
     logit-variance minimization on a shared output head.
  3. Rhythmic wake-sleep cycles (alternating wake phases on Task B and offline
     replay phases) compared against interleaved replay under matched budget.
  4. Legacy v0.2 signed-label (y in {-1, +1}) sensitivity audit reproducing the
     author's original exploratory script verbatim for full provenance.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

D_DEFAULT = 20
BUFFER_GRID = [0, 100, 250, 500, 1000, 1500, 2000]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def make_true_weights(seed: int, lo: int, hi: int, d: int = D_DEFAULT) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=np.float64)
    w[lo:hi] = rng.choice([-1.0, 1.0], size=hi - lo)
    return w


def make_binary_task_data(
    w: np.ndarray,
    n: int,
    seed: int,
    d: int = D_DEFAULT,
    signed_labels: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate linearly separable binary classification data on {-1, +1}^d.

    For canonical Bernoulli logistic regression, y in {0.0, 1.0}.
    For legacy v0.2 provenance mode (signed_labels=True), y in {-1.0, +1.0}.
    """
    rng = np.random.default_rng(seed + 9999)
    X = rng.choice([-1.0, 1.0], size=(n, d))
    y_signed = np.sign(X @ w)
    y_signed[y_signed == 0] = 1.0
    if signed_labels:
        return X, y_signed
    return X, (y_signed + 1.0) * 0.5


def evaluate_metrics(
    W: np.ndarray,
    b: float,
    X: np.ndarray,
    y: np.ndarray,
    signed_labels: bool = False,
    n_bins: int = 10,
) -> Dict[str, float]:
    logits = X @ W + b
    probs = sigmoid(logits)
    if signed_labels:
        pred = np.sign(logits)
        pred[pred == 0] = 1.0
        acc = float((pred == y).mean())
        y01 = (y + 1.0) * 0.5
    else:
        pred = (logits >= 0.0).astype(np.float64)
        acc = float((pred == y).mean())
        y01 = y

    brier = float(np.mean((probs - y01) ** 2))

    # Expected Calibration Error (10 equal-width bins on predicted confidence)
    conf = np.where(probs >= 0.5, probs, 1.0 - probs)
    correct = ((probs >= 0.5).astype(np.float64) == y01).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    n_total = len(y01)
    for k in range(n_bins):
        lo_e, hi_e = edges[k], edges[k + 1]
        if k == n_bins - 1:
            mask = (conf >= lo_e) & (conf <= hi_e)
        else:
            mask = (conf >= lo_e) & (conf < hi_e)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n_total) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))

    return {"accuracy": acc, "brier": brier, "ece": float(ece)}


def train_full_batch_gd(
    X: np.ndarray,
    y: np.ndarray,
    W: np.ndarray,
    b: float,
    epochs: int,
    lr: float = 0.1,
    wd: float = 1e-4,
    replay: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    track_trajectory: bool = False,
    a_slice: slice = slice(0, 10),
    b_slice: slice = slice(10, 20),
    wA_true: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, List[Dict[str, float]]]:
    W = W.copy()
    if replay is not None and len(replay[0]) > 0:
        Xb = np.vstack([X, replay[0]])
        yb = np.concatenate([y, replay[1]])
    else:
        Xb, yb = X, y
    n = len(Xb)
    traj: List[Dict[str, float]] = []

    for ep in range(epochs + 1):
        p = sigmoid(Xb @ W + b)
        grad_W = (Xb.T @ (p - yb)) / n + wd * W
        grad_b = float((p - yb).mean())

        if track_trajectory and (ep % 10 == 0 or ep == epochs):
            wA_vec = W[a_slice]
            wB_vec = W[b_slice]
            gA_vec = grad_W[a_slice]
            norm_a = float(np.linalg.norm(wA_vec))
            norm_b = float(np.linalg.norm(wB_vec))
            if np.std(gA_vec) > 1e-12 and np.std(wA_vec) > 1e-12:
                corr = float(np.corrcoef(gA_vec, wA_vec)[0, 1])
            else:
                corr = float("nan")
            cos_true = float("nan")
            if wA_true is not None and norm_a > 1e-12:
                wt = wA_true[a_slice]
                cos_true = float(np.dot(wA_vec, wt) / (norm_a * np.linalg.norm(wt)))
            traj.append({
                "epoch": ep,
                "norm_wA": norm_a,
                "norm_wB": norm_b,
                "corr_gradA_wA": corr,
                "cos_wA_true": cos_true,
            })

        if ep < epochs:
            W -= lr * grad_W
            b -= lr * grad_b

    return W, b, traj


def run_sequential_condition(
    wB_lo: int,
    wB_hi: int,
    buffer: int,
    seed: int,
    epochs: int = 300,
    lr: float = 0.1,
    wd: float = 1e-4,
    signed_labels: bool = False,
) -> Dict[str, Any]:
    wA = make_true_weights(seed, 0, 10)
    wB = make_true_weights(seed + 1000, wB_lo, wB_hi)
    XA, yA = make_binary_task_data(wA, 2000, seed, signed_labels=signed_labels)
    XAt, yAt = make_binary_task_data(wA, 1000, seed + 2, signed_labels=signed_labels)
    XB, yB = make_binary_task_data(wB, 2000, seed + 1, signed_labels=signed_labels)
    XBt, yBt = make_binary_task_data(wB, 1000, seed + 3, signed_labels=signed_labels)

    W = np.zeros(D_DEFAULT, dtype=np.float64)
    b = 0.0
    W, b, _ = train_full_batch_gd(XA, yA, W, b, epochs=epochs, lr=lr, wd=wd)
    m_A0 = evaluate_metrics(W, b, XAt, yAt, signed_labels=signed_labels)

    norm_wA_before = float(np.linalg.norm(W[:10]))
    norm_wB_before = float(np.linalg.norm(W[wB_lo:wB_hi]))

    # Measure initial gradient alignment on pure Task B before replay
    p_init = sigmoid(XB @ W + b)
    grad_init_A = ((XB.T @ (p_init - yB)) / len(XB) + wd * W)[:10]
    corr_init = float(np.corrcoef(grad_init_A, W[:10])[0, 1])

    replay = (XA[:buffer], yA[:buffer]) if buffer > 0 else None
    W, b, traj = train_full_batch_gd(
        XB,
        yB,
        W,
        b,
        epochs=epochs,
        lr=lr,
        wd=wd,
        replay=replay,
        track_trajectory=True,
        a_slice=slice(0, 10),
        b_slice=slice(wB_lo, wB_hi),
        wA_true=wA,
    )

    m_A1 = evaluate_metrics(W, b, XAt, yAt, signed_labels=signed_labels)
    m_B1 = evaluate_metrics(W, b, XBt, yBt, signed_labels=signed_labels)

    return {
        "A0_acc": m_A0["accuracy"],
        "A0_brier": m_A0["brier"],
        "A0_ece": m_A0["ece"],
        "A1_acc": m_A1["accuracy"],
        "A1_brier": m_A1["brier"],
        "A1_ece": m_A1["ece"],
        "B1_acc": m_B1["accuracy"],
        "B1_brier": m_B1["brier"],
        "B1_ece": m_B1["ece"],
        "avg_acc": 0.5 * (m_A1["accuracy"] + m_B1["accuracy"]),
        "avg_brier": 0.5 * (m_A1["brier"] + m_B1["brier"]),
        "norm_wA_before": norm_wA_before,
        "norm_wA_after": float(np.linalg.norm(W[:10])),
        "norm_wB_before": norm_wB_before,
        "norm_wB_after": float(np.linalg.norm(W[wB_lo:wB_hi])),
        "corr_init_gradA_wA": corr_init,
        "trajectory": traj,
    }


def run_joint_condition(
    wB_lo: int,
    wB_hi: int,
    seed: int,
    epochs: int = 600,
    lr: float = 0.1,
    wd: float = 1e-4,
    signed_labels: bool = False,
) -> Dict[str, float]:
    wA = make_true_weights(seed, 0, 10)
    wB = make_true_weights(seed + 1000, wB_lo, wB_hi)
    XA, yA = make_binary_task_data(wA, 2000, seed, signed_labels=signed_labels)
    XB, yB = make_binary_task_data(wB, 2000, seed + 1, signed_labels=signed_labels)
    XAt, yAt = make_binary_task_data(wA, 1000, seed + 2, signed_labels=signed_labels)
    XBt, yBt = make_binary_task_data(wB, 1000, seed + 3, signed_labels=signed_labels)

    X = np.vstack([XA, XB])
    y = np.concatenate([yA, yB])
    W = np.zeros(D_DEFAULT, dtype=np.float64)
    b = 0.0
    W, b, _ = train_full_batch_gd(X, y, W, b, epochs=epochs, lr=lr, wd=wd)
    m_A = evaluate_metrics(W, b, XAt, yAt, signed_labels=signed_labels)
    m_B = evaluate_metrics(W, b, XBt, yBt, signed_labels=signed_labels)
    return {
        "A1_acc": m_A["accuracy"],
        "A1_brier": m_A["brier"],
        "A1_ece": m_A["ece"],
        "B1_acc": m_B["accuracy"],
        "B1_brier": m_B["brier"],
        "B1_ece": m_B["ece"],
        "avg_acc": 0.5 * (m_A["accuracy"] + m_B["accuracy"]),
        "avg_brier": 0.5 * (m_A["brier"] + m_B["brier"]),
    }


def run_rhythmic_wake_sleep(
    wB_lo: int,
    wB_hi: int,
    buffer: int,
    seed: int,
    n_cycles: int = 10,
    wake_epochs: int = 20,
    sleep_epochs: int = 10,
    lr: float = 0.1,
    wd: float = 1e-4,
) -> Dict[str, float]:
    """Alternating Wake-Sleep Rhythm under exact matched 2:1 B:A epoch budget
    (total 300 epochs: 200 wake on B + 100 offline sleep on replayed A).
    Matches the 33.3% old-task weight of interleaved replay (buffer=1000)."""
    wA = make_true_weights(seed, 0, 10)
    wB = make_true_weights(seed + 1000, wB_lo, wB_hi)
    XA, yA = make_binary_task_data(wA, 2000, seed, signed_labels=False)
    XAt, yAt = make_binary_task_data(wA, 1000, seed + 2, signed_labels=False)
    XB, yB = make_binary_task_data(wB, 2000, seed + 1, signed_labels=False)
    XBt, yBt = make_binary_task_data(wB, 1000, seed + 3, signed_labels=False)

    W = np.zeros(D_DEFAULT, dtype=np.float64)
    b = 0.0
    W, b, _ = train_full_batch_gd(XA, yA, W, b, epochs=300, lr=lr, wd=wd)
    m_A0 = evaluate_metrics(W, b, XAt, yAt)

    X_sleep = XA[:buffer]
    y_sleep = yA[:buffer]

    for _ in range(n_cycles):
        W, b, _ = train_full_batch_gd(XB, yB, W, b, epochs=wake_epochs, lr=lr, wd=wd)
        W, b, _ = train_full_batch_gd(X_sleep, y_sleep, W, b, epochs=sleep_epochs, lr=lr, wd=wd)

    m_A1 = evaluate_metrics(W, b, XAt, yAt)
    m_B1 = evaluate_metrics(W, b, XBt, yBt)
    return {
        "A0_acc": m_A0["accuracy"],
        "A1_acc": m_A1["accuracy"],
        "A1_brier": m_A1["brier"],
        "A1_ece": m_A1["ece"],
        "B1_acc": m_B1["accuracy"],
        "B1_brier": m_B1["brier"],
        "B1_ece": m_B1["ece"],
        "avg_acc": 0.5 * (m_A1["accuracy"] + m_B1["accuracy"]),
        "avg_brier": 0.5 * (m_A1["brier"] + m_B1["brier"]),
    }


def _aggregate(records: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [r[k] for r in records]
        agg[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
    return agg


def run_full_benchmark(n_seeds: int = 20) -> Dict[str, Any]:
    seeds = list(range(n_seeds))
    seq_keys = [
        "A0_acc", "A0_brier", "A0_ece",
        "A1_acc", "A1_brier", "A1_ece",
        "B1_acc", "B1_brier", "B1_ece",
        "avg_acc", "avg_brier",
        "norm_wA_before", "norm_wA_after",
        "norm_wB_before", "norm_wB_after",
        "corr_init_gradA_wA",
    ]
    joint_keys = ["A1_acc", "A1_brier", "A1_ece", "B1_acc", "B1_brier", "B1_ece", "avg_acc", "avg_brier"]

    # Experiment 1: Dose-Response & Calibration Grid (Overlapping & Non-Overlapping)
    dose_results: Dict[str, List[Dict[str, Any]]] = {"overlapping": [], "non_overlapping": []}
    for regime, (lo, hi) in [("overlapping", (5, 15)), ("non_overlapping", (10, 20))]:
        for buf in BUFFER_GRID:
            recs = [run_sequential_condition(lo, hi, buf, s, wd=1e-4, signed_labels=False) for s in seeds]
            entry = {"regime": regime, "buffer": buf, "replay_ratio": round(buf / 2000.0, 3)}
            entry.update(_aggregate(recs, seq_keys))
            dose_results[regime].append(entry)

    joint_baselines = {
        "overlapping": _aggregate(
            [run_joint_condition(5, 15, s, wd=1e-4, signed_labels=False) for s in seeds], joint_keys
        ),
        "non_overlapping": _aggregate(
            [run_joint_condition(10, 20, s, wd=1e-4, signed_labels=False) for s in seeds], joint_keys
        ),
    }

    # Experiment 2: Zero-Weight-Decay Ablation & Epoch Trajectories (Non-Overlapping, buffer=0)
    wd_ablation: List[Dict[str, Any]] = []
    trajectories: Dict[str, List[Dict[str, float]]] = {}
    for wd_val in [0.0, 1e-4, 1e-2]:
        recs = [run_sequential_condition(10, 20, 0, s, wd=wd_val, signed_labels=False) for s in seeds]
        row = {"wd": wd_val}
        row.update(_aggregate(recs, seq_keys))
        wd_ablation.append(row)

        # Average trajectory across seeds
        n_pts = len(recs[0]["trajectory"])
        avg_traj = []
        for idx in range(n_pts):
            ep = recs[0]["trajectory"][idx]["epoch"]
            avg_traj.append({
                "epoch": ep,
                "norm_wA": round(float(np.mean([r["trajectory"][idx]["norm_wA"] for r in recs])), 4),
                "norm_wB": round(float(np.mean([r["trajectory"][idx]["norm_wB"] for r in recs])), 4),
                "corr_gradA_wA": round(float(np.nanmean([r["trajectory"][idx]["corr_gradA_wA"] for r in recs])), 4),
                "cos_wA_true": round(float(np.nanmean([r["trajectory"][idx]["cos_wA_true"] for r in recs])), 4),
            })
        trajectories[f"wd_{wd_val}"] = avg_traj

    # Also save trajectory with replay buffer=1000 (wd=1e-4) for comparison chart
    recs_rep = [run_sequential_condition(10, 20, 1000, s, wd=1e-4, signed_labels=False) for s in seeds]
    avg_traj_rep = []
    for idx in range(len(recs_rep[0]["trajectory"])):
        ep = recs_rep[0]["trajectory"][idx]["epoch"]
        avg_traj_rep.append({
            "epoch": ep,
            "norm_wA": round(float(np.mean([r["trajectory"][idx]["norm_wA"] for r in recs_rep])), 4),
            "norm_wB": round(float(np.mean([r["trajectory"][idx]["norm_wB"] for r in recs_rep])), 4),
            "corr_gradA_wA": round(float(np.nanmean([r["trajectory"][idx]["corr_gradA_wA"] for r in recs_rep])), 4),
            "cos_wA_true": round(float(np.nanmean([r["trajectory"][idx]["cos_wA_true"] for r in recs_rep])), 4),
        })
    trajectories["non_overlap_buf1000"] = avg_traj_rep

    # Experiment 3: Rhythmic Wake-Sleep (10 cycles x [20 wake + 10 sleep]) vs Single Late Sleep Block (1 x [200 + 100])
    rhythm_keys = ["A0_acc", "A1_acc", "A1_brier", "A1_ece", "B1_acc", "B1_brier", "B1_ece", "avg_acc", "avg_brier"]
    rhythm_results = {}
    for regime, (lo, hi) in [("overlapping", (5, 15)), ("non_overlapping", (10, 20))]:
        rhythm_results[regime] = {
            "buf_1000": _aggregate(
                [run_rhythmic_wake_sleep(lo, hi, 1000, s, n_cycles=10, wake_epochs=20, sleep_epochs=10) for s in seeds],
                rhythm_keys,
            ),
            "late_block_1000": _aggregate(
                [run_rhythmic_wake_sleep(lo, hi, 1000, s, n_cycles=1, wake_epochs=200, sleep_epochs=100) for s in seeds],
                rhythm_keys,
            ),
        }

    # Experiment 4: Legacy v0.2 Signed-Label Provenance Check (10 seeds, exact v0.2 script setup)
    legacy_seeds = list(range(10))
    legacy_rows = []
    for name, lo, hi, buf in [
        ("overlapping_buf0", 5, 15, 0),
        ("overlapping_buf500", 5, 15, 500),
        ("overlapping_buf1000", 5, 15, 1000),
        ("overlapping_buf2000", 5, 15, 2000),
        ("non_overlapping_buf0", 10, 20, 0),
        ("non_overlapping_buf1000", 10, 20, 1000),
    ]:
        recs = [run_sequential_condition(lo, hi, buf, s, wd=1e-4, signed_labels=True) for s in legacy_seeds]
        row = {"condition": name, "buffer": buf}
        row.update(_aggregate(recs, ["A0_acc", "A1_acc", "B1_acc", "norm_wA_before", "norm_wA_after", "norm_wB_before", "norm_wB_after", "corr_init_gradA_wA"]))
        legacy_rows.append(row)
    legacy_joint = _aggregate(
        [run_joint_condition(5, 15, s, wd=1e-4, signed_labels=True) for s in legacy_seeds],
        ["A1_acc", "B1_acc"],
    )

    payload: Dict[str, Any] = {
        "metadata": {
            "generated_date": "2026-12-28",
            "version": "1.0.0",
            "n_seeds_canonical": n_seeds,
            "n_seeds_legacy_v02": 10,
            "d": D_DEFAULT,
            "n_train": 2000,
            "n_test": 1000,
            "epochs_per_task": 300,
            "lr": 0.1,
            "default_wd": 1e-4,
            "note": "Canonical model uses standard Bernoulli logistic regression (y in {0, 1}); legacy_v02_audit reproduces original signed-label script (y in {-1, +1}) verbatim.",
        },
        "experiment_1_dose_response": dose_results,
        "joint_baselines": joint_baselines,
        "experiment_2_wd_ablation": wd_ablation,
        "experiment_2_trajectories": trajectories,
        "experiment_3_rhythmic_wake_sleep": rhythm_results,
        "experiment_4_legacy_v02_audit": {
            "sequential": legacy_rows,
            "joint": legacy_joint,
        },
    }

    canonical_json = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    payload["metadata"]["sha256"] = hashlib.sha256(canonical_json).hexdigest()
    return payload
