# ai-dream-replay-lab (SW-06)

[![Zenodo Software DOI](https://img.shields.io/badge/Zenodo%20SW--06-10.5281%2Fzenodo.25716465-blue)](https://doi.org/10.5281/zenodo.25716465)
[![English Working Paper DOI](https://img.shields.io/badge/Working%20Paper%20(EN)-10.5281%2Fzenodo.25716463-green)](https://doi.org/10.5281/zenodo.25716463)
[![Chinese Working Paper DOI](https://img.shields.io/badge/Working%20Paper%20(ZH)-10.5281%2Fzenodo.25716448-teal)](https://doi.org/10.5281/zenodo.25716448)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)

**Reproducible simulation engine, 12-assertion deterministic referee auditor, and publication-grade bilingual SVG/PNG figure generator for sequential learning, sleep-like replay dose-response, orthogonal weight-pruning dynamics, Brier/ECE calibration, and rhythmic wake-sleep consolidation (SW-06, v1.0.0).**

> **Research-Nature Disclosure:** This repository implements a canonical $d = 20$ Bernoulli logistic regression toy-model benchmark (20 fixed seeds per condition) designed to isolate qualitative and mechanistic laws of forgetting, replay capacity allocation, and calibration rather than to forecast production-scale deep neural network telemetry.

---

## Companion Publications

- **English Working Paper (Pure English):** *Do AI Systems Dream? A Three-Layer Analysis of Sleep-like Replay Algorithms, from Wake-Sleep and Experience Replay to Sleep-Time Compute and Calibration* — Cheng-An Chen (ORCID: [0009-0001-7776-8742](https://orcid.org/0009-0001-7776-8742)), DOI: [`10.5281/zenodo.25716463`](https://doi.org/10.5281/zenodo.25716463)
- **Traditional Chinese Working Paper (Bilingual Title & Abstracts):** *AI 會做夢嗎？把「夢」拆成三層之後：從醒睡演算法、經驗重播到離線思考與校正之機制分析* — DOI: [`10.5281/zenodo.25716448`](https://doi.org/10.5281/zenodo.25716448)
- **Software Archive (SW-06):** `ai-dream-replay-lab v1.0.0`, DOI: [`10.5281/zenodo.25716465`](https://doi.org/10.5281/zenodo.25716465)

---

## What Is Included

1. **Canonical Simulation Engine (`src/ai_dream_lab/model.py`)**
   - **Experiment 1 (Replay Dose-Response & Calibration Grid):** 7 replay buffer levels (`0, 100, 250, 500, 1000, 1500, 2000`) across overlapping (`dims 0–9` vs. `5–14`) and strictly non-overlapping (`dims 0–9` vs. `10–19`) task pairs plus joint-training baselines (20 seeds). Tracks accuracy, Brier score, and 10-bin Expected Calibration Error (ECE).
   - **Experiment 2 (Zero-Weight-Decay Ablation & Weight-Norm Trajectories):** Sweeps `wd ∈ {0.0, 1e-4, 1e-2}` under orthogonal tasks (`buffer = 0`), proving that 95.2% contraction of `‖W_A‖₂` (`3.18 → 0.15`, `corr = +0.9953`) occurs even at `wd = 0.0` via shared-head cross-entropy logit-variance minimization.
   - **Experiment 3 (Rhythmic Wake-Sleep vs. Single Late Sleep Block):** Compares 10 frequent alternating wake-sleep cycles (`10 × [20 wake + 10 sleep]`) against 1 deferred sleep block (`1 × [200 wake + 100 sleep]`) under an identical 300-epoch compute budget, exposing reverse catastrophic forgetting in deferred blocks (`A = 0.908 / B = 0.616`).
   - **Experiment 4 (Legacy v0.2 Provenance Audit):** Reproduces the original signed-label (`y ∈ {-1, +1}`) exploratory script (`legacy/ai_dream_experiment_v02.py`) verbatim (`max diff = 0.0005`), confirming full invariance of all qualitative conclusions.
2. **Independent 12-Assertion Referee (`src/ai_dream_lab/referee.py`)**
   - Verifies all 12 mechanistic and numerical assertions (`12/12 PASS`) with SHA-256 checksum validation (`891ad4025a55a6ef...`).
3. **Bilingual Publication-Grade Figure Generator (`src/ai_dream_lab/charts.py`)**
   - Generates 3 vector SVG + high-DPI PNG figures in both Traditional Chinese (`_ZH`) and pure English (`_EN`) inside `assets/`.

---

## Quick Start

```bash
pip install -e .
# 1. Run full 20-seed benchmark
ai-dream-lab run --seeds 20 --out results/benchmark_results.json

# 2. Verify all 12 independent deterministic referee assertions
ai-dream-lab verify --results results/benchmark_results.json

# 3. Regenerate all bilingual SVG/PNG figures
ai-dream-lab charts --results results/benchmark_results.json --assets-dir assets
```

---

## Repository Structure

```text
ai-dream-replay-lab/
├── CITATION.cff                         # Machine-readable citation metadata (SW-06 & Paper DOIs)
├── LICENSE                              # MIT License
├── pyproject.toml                       # Python packaging metadata (NumPy only)
├── README.md                            # Documentation & quick-start guide
├── src/ai_dream_lab/
│   ├── __init__.py
│   ├── model.py                         # Core 4-experiment sequential-learning & replay engine
│   ├── referee.py                       # 12-assertion independent deterministic auditor
│   ├── charts.py                        # Bilingual SVG & PNG publication figure generator
│   └── cli.py                           # CLI entry point (run / verify / charts)
├── results/
│   └── benchmark_results.json           # Verified 20-seed outputs + SHA-256 checksum
├── assets/
│   ├── fig1_three_layer_architecture_{ZH,EN}.{svg,png}
│   ├── fig2_replay_dose_frontier_{ZH,EN}.{svg,png}
│   └── fig3_forgetting_dynamics_ablation_{ZH,EN}.{svg,png}
└── legacy/
    ├── ai_dream_experiment_v02.py       # Original v0.2 signed-label script (preserved verbatim)
    └── ai-dream-experiment-output-v02.json
```

---

## Related Open-Science Works by the Author

- **DS-7 Multilingual LLM Stress Benchmark:** [`10.5281/zenodo.25642375`](https://doi.org/10.5281/zenodo.25642375)
- **Ensemble Learning & Calibration Benchmark:** [`10.5281/zenodo.25566165`](https://doi.org/10.5281/zenodo.25566165)
- **Mechanism Design & Goodhart KPI Gaming Dataset:** [`10.5281/zenodo.25636632`](https://doi.org/10.5281/zenodo.25636632)
- **Bilingual Cognitive Routing Protocol (BCRP, SW-05):** [`10.5281/zenodo.25713042`](https://doi.org/10.5281/zenodo.25713042) · Software: [`10.5281/zenodo.25713045`](https://doi.org/10.5281/zenodo.25713045)
- **Local AI VRAM Scheduling & Batching Lab (SW-04):** [`10.5281/zenodo.25710521`](https://doi.org/10.5281/zenodo.25710521) · Software: [`10.5281/zenodo.25710523`](https://doi.org/10.5281/zenodo.25710523)
