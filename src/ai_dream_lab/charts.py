# -*- coding: utf-8 -*-
"""Publication-grade SVG & PNG figure generator for ai-dream-replay-lab (SW-06).

Generates 3 crisp figures in both Traditional Chinese (_ZH) and pure English (_EN):
  - Fig 1: Three-Layer Analytical Architecture & Signal-Noise Duality
  - Fig 2: Replay Dose-Response Curves & Calibration (Brier Score)
  - Fig 3: Orthogonal Weight-Norm Pruning Dynamics (wd=0 Ablation) & Strategy Comparison

Uses pure SVG generation (zero external plotting dependencies) plus optional
headless Chrome rasterization to high-DPI PNG for Word (.docx) embedding.
"""

from __future__ import annotations

import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple


FONT_ZH = "'Noto Sans CJK TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif"
FONT_EN = "'Inter', 'Helvetica Neue', Arial, sans-serif"


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def build_fig1_architecture(lang: str = "zh") -> str:
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    if is_zh:
        title = "圖 1｜「AI 會做夢嗎？」三層拆解架構與訊號—雜訊雙面機制"
        subtitle = "剝離體驗層的意識爭論，對齊功能層的離線重播機制與設計層的工程演算法庫"
        layers = [
            ("第一層：體驗層（Experience）", "結論：NO（目前無證據，且屬不可證偽邊界）", "#FDF2F2", "#C53030", "#9B2C2C",
             ["• LLM 在工作階段間無連續狀態，缺乏生物睡眠架構與現象意識證據",
              "• 幻覺（Confabulation）雖無外部輸入卻屬評測獎勵猜測之失敗模式，非夢"]),
            ("第二層：功能層（Function）", "結論：YES（1995 至今已有實證有效之離線重播）", "#EBF8FF", "#2B6CB0", "#1E4E79",
             ["• Wake-Sleep（1995）、Experience Replay（1992/2015）、World Models（2018）",
              "• 睡眠式重播 SRC（Tadros 2022 抗遺忘；Delanois 2026 改善 Brier 校正）"]),
            ("第三層：設計層（Design）", "結論：YES（「夢」是可借用的系統設計演算法庫）", "#F0FFF4", "#2F855A", "#22543D",
             ["• 週期性離線固化（Train / Sleep 節奏交替）＋ Sleep-time Compute 離線預運算",
              "• 拒答友善評測（Penalize Confident Errors）＋ 地端離峰 GPU 排程治理"]),
        ]
        bot_title = "底層第一性原理：訊號與雜訊的任務相對性（Signal-Noise Task Relativity）"
        cure_t = "解藥（Cure）：離線重播／做夢"
        cure_b = "無外部輸入時以內部重播撈回舊訊號，抵抗新任務將舊維度視為雜訊修剪"
        dis_t = "病症（Disease）：幻覺／說夢話"
        dis_b = "訓練資料僅出現一次之事實（Singleton）統計上等同雜訊，被評測逼迫自信編造"
    else:
        title = "Figure 1. Three-Layer Analytical Architecture and Signal-Noise Duality"
        subtitle = "Disentangling phenomenal experience from verifiable offline replay functions and borrowable engineering designs"
        layers = [
            ("Layer 1: Experience", "Answer: NO (No evidence; unfalsifiable boundary)", "#FDF2F2", "#C53030", "#9B2C2C",
             ["• Stateless LLMs lack sleep architecture, continuous inter-session state, and phenomenal evidence",
              "• Hallucination (confabulation) mimics unprompted generation but is an incentive-shaped failure mode"]),
            ("Layer 2: Function", "Answer: YES (Verified offline replay mechanisms since 1995)", "#EBF8FF", "#2B6CB0", "#1E4E79",
             ["• Wake-Sleep (1995), Experience Replay (1992/2015), Deep Generative Replay (2017), World Models (2018)",
              "• Sleep Replay Consolidation: anti-forgetting (Tadros et al., 2022) & post-training calibration (Delanois et al., 2026)"]),
            ("Layer 3: Design", "Answer: YES (Dreaming as a borrowable algorithm library)", "#F0FFF4", "#2F855A", "#22543D",
             ["• Rhythmic wake-sleep consolidation cycles & offline Sleep-time Compute pre-computation (Lin et al., 2025)",
              "• Abstention-aware evaluation (Kalai et al., 2025) & off-peak local GPU scheduling economics"]),
        ]
        bot_title = "First-Principles Mechanism: Task-Relative Signal-Noise Separation"
        cure_t = "Cure: Offline Generative Replay (Dreaming)"
        cure_b = "Replays stored or internal traces offline so new-task updates do not prune old features as noise"
        dis_t = "Disease: Singleton Confabulation (Hallucination)"
        dis_b = "Facts seen once (singletons) are statistically indistinguishable from noise; binary grading rewards guessing"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540" style="background:#FFFFFF;font-family:{font};">',
        '<defs><filter id="sh" x="-4%" y="-4%" width="108%" height="112%">'
        '<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/></filter></defs>',
        f'<text x="480" y="34" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{_esc(title)}</text>',
        f'<text x="480" y="56" text-anchor="middle" font-size="12" fill="#475569">{_esc(subtitle)}</text>',
    ]

    y = 76
    for l_name, verdict, bg, border, vc, bullets in layers:
        parts.append(f'<rect x="34" y="{y}" width="892" height="96" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.5" filter="url(#sh)"/>')
        parts.append(f'<rect x="34" y="{y}" width="8" height="96" rx="3" fill="{border}"/>')
        parts.append(f'<text x="58" y="{y+27}" font-size="14.5" font-weight="700" fill="#0F172A">{_esc(l_name)}</text>')
        parts.append(f'<text x="908" y="{y+27}" text-anchor="end" font-size="13" font-weight="700" fill="{vc}">{_esc(verdict)}</text>')
        parts.append(f'<text x="58" y="{y+54}" font-size="12" fill="#334155">{_esc(bullets[0])}</text>')
        parts.append(f'<text x="58" y="{y+78}" font-size="12" fill="#334155">{_esc(bullets[1])}</text>')
        y += 110

    # Bottom signal-noise duality panel
    by = 412
    parts.append(f'<rect x="34" y="{by}" width="892" height="108" rx="10" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>')
    parts.append(f'<text x="480" y="{by+24}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1E293B">{_esc(bot_title)}</text>')
    # Cure card
    parts.append(f'<rect x="52" y="{by+36}" width="414" height="58" rx="7" fill="#ECFDF5" stroke="#34D399" stroke-width="1.2"/>')
    parts.append(f'<text x="66" y="{by+57}" font-size="12.5" font-weight="700" fill="#065F46">{_esc(cure_t)}</text>')
    parts.append(f'<text x="66" y="{by+78}" font-size="11" fill="#1E293B">{_esc(cure_b)}</text>')
    # Disease card
    parts.append(f'<rect x="494" y="{by+36}" width="414" height="58" rx="7" fill="#FEF2F2" stroke="#F87171" stroke-width="1.2"/>')
    parts.append(f'<text x="508" y="{by+57}" font-size="12.5" font-weight="700" fill="#991B1B">{_esc(dis_t)}</text>')
    parts.append(f'<text x="508" y="{by+78}" font-size="11" fill="#1E293B">{_esc(dis_b)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_fig2_dose_response(data: Dict[str, Any], lang: str = "zh") -> str:
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    ov = data["experiment_1_dose_response"]["overlapping"]
    nov = data["experiment_1_dose_response"]["non_overlapping"]
    j_ov = data["joint_baselines"]["overlapping"]

    if is_zh:
        title = "圖 2｜重播緩衝區劑量效應：穩定度—可塑性權衡與舊任務機率校正（20 隨機種子）"
        p1_t = "(a) 舊任務留存率 vs. 新任務準確率（重疊與不重疊特徵）"
        p2_t = "(b) 舊任務 Brier 分數校正改善（越低越準確）"
        xlab = "重播緩衝區樣本數（Replay Buffer Size）"
        y1lab = "測試準確率（Test Accuracy）"
        y2lab = "舊任務 Brier 分數（Brier Score ↓）"
        leg_ov_a = "重疊：舊任務 A"
        leg_ov_b = "重疊：新任務 B"
        leg_nov_a = "不重疊：舊任務 A"
        leg_nov_b = "不重疊：新任務 B"
        leg_joint = f"聯合訓練 A/B（{j_ov['A1_acc']['mean']:.3f}）"
        leg_br_ov = "重疊任務（Brier A）"
        leg_br_nov = "不重疊任務（Brier A）"
        leg_br_j = f"聯合訓練基準（{j_ov['A1_brier']['mean']:.3f}）"
    else:
        title = "Figure 2. Replay Dose-Response: Stability-Plasticity Tradeoff and Old-Task Calibration (20 Seeds)"
        p1_t = "(a) Old-Task Retention vs. New-Task Plasticity"
        p2_t = "(b) Old-Task Brier Score Calibration (Lower Is Better)"
        xlab = "Replay Buffer Size (Old-Task Samples Interleaved)"
        y1lab = "Test Accuracy"
        y2lab = "Old-Task Brier Score (↓)"
        leg_ov_a = "Overlap: Old Task A"
        leg_ov_b = "Overlap: New Task B"
        leg_nov_a = "Non-Overlap: Old Task A"
        leg_nov_b = "Non-Overlap: New Task B"
        leg_joint = f"Joint Baseline ({j_ov['A1_acc']['mean']:.3f})"
        leg_br_ov = "Overlapping (Brier A)"
        leg_br_nov = "Non-Overlapping (Brier A)"
        leg_br_j = f"Joint Baseline ({j_ov['A1_brier']['mean']:.3f})"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 460" width="980" height="460" style="background:#FFFFFF;font-family:{font};">',
        f'<text x="490" y="30" text-anchor="middle" font-size="16.5" font-weight="700" fill="#0F172A">{_esc(title)}</text>',
    ]

    # Helper for panel mapping
    def map_x(val: float, x0: float, w: float) -> float:
        return x0 + (val / 2000.0) * w

    def map_y(val: float, y0: float, h: float, ymin: float, ymax: float) -> float:
        return y0 + h - ((val - ymin) / (ymax - ymin)) * h

    # --- Panel 1 (left): x=72..468, y=75..345 ---
    x0, y0, pw, ph = 72.0, 75.0, 396.0, 270.0
    parts.append(f'<text x="{x0 + pw/2}" y="60" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">{_esc(p1_t)}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>')

    # Y gridlines 0.50 to 1.00
    for yv in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        py = map_y(yv, y0, ph, 0.48, 1.02)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x0-8}" y="{py+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv:.2f}</text>')

    for xv in [0, 500, 1000, 1500, 2000]:
        px = map_x(xv, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#E2E8F0" stroke-width="0.8"/>')
        parts.append(f'<text x="{px:.1f}" y="{y0+ph+17}" text-anchor="middle" font-size="10.5" fill="#475569">{xv}</text>')

    parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(xlab)}</text>')
    parts.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 20 {y0+ph/2})">{_esc(y1lab)}</text>')

    # Joint reference line
    jy = map_y(j_ov["A1_acc"]["mean"], y0, ph, 0.48, 1.02)
    parts.append(f'<line x1="{x0}" y1="{jy:.1f}" x2="{x0+pw}" y2="{jy:.1f}" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5,4"/>')

    def draw_series(rows, key, color, dash="", marker="circle"):
        pts = [(map_x(r["buffer"], x0, pw), map_y(r[key]["mean"], y0, ph, 0.48, 1.02)) for r in rows]
        # Shaded +/- 1 std band for primary overlapping series
        if not dash:
            up = [(map_x(r["buffer"], x0, pw), map_y(min(1.01, r[key]["mean"] + r[key]["std"]), y0, ph, 0.48, 1.02)) for r in rows]
            dn = [(map_x(r["buffer"], x0, pw), map_y(max(0.48, r[key]["mean"] - r[key]["std"]), y0, ph, 0.48, 1.02)) for r in rows]
            poly = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in up + list(reversed(dn)))
            parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.12"/>')
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        poly_line = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)
        parts.append(f'<polyline points="{poly_line}" fill="none" stroke="{color}" stroke-width="2.3"{d_attr}/>')
        for px, py in pts:
            if marker == "circle":
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{color}" stroke="#FFF" stroke-width="1"/>')
            else:
                parts.append(f'<rect x="{px-3.3:.1f}" y="{py-3.3:.1f}" width="6.6" height="6.6" fill="{color}" stroke="#FFF" stroke-width="1"/>')

    draw_series(ov, "A1_acc", "#1D4ED8", "", "circle")
    draw_series(ov, "B1_acc", "#DC2626", "", "circle")
    draw_series(nov, "A1_acc", "#0EA5E9", "5,3", "square")
    draw_series(nov, "B1_acc", "#F97316", "5,3", "square")

    # Legend under Panel 1
    ly = 408
    leg_items = [
        (55, "#1D4ED8", "", leg_ov_a),
        (210, "#DC2626", "", leg_ov_b),
        (365, "#64748B", "4,3", leg_joint),
        (55, "#0EA5E9", "4,2", leg_nov_a),
        (210, "#F97316", "4,2", leg_nov_b),
    ]
    for idx, (lx, col, dsh, txt) in enumerate(leg_items):
        ry = ly if idx < 3 else ly + 22
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(f'<line x1="{lx}" y1="{ry}" x2="{lx+22}" y2="{ry}" stroke="{col}" stroke-width="2.3"{da}/>')
        parts.append(f'<text x="{lx+28}" y="{ry+4}" font-size="10.5" fill="#1E293B">{_esc(txt)}</text>')

    # --- Panel 2 (right): Brier Score on Old Task A, x=556..946, y=75..345 ---
    x2, y2, pw2, ph2 = 556.0, 75.0, 390.0, 270.0
    parts.append(f'<text x="{x2 + pw2/2}" y="60" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">{_esc(p2_t)}</text>')
    parts.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>')

    bmin, bmax = 0.14, 0.42
    for bv in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
        py = map_y(bv, y2, ph2, bmin, bmax)
        parts.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x2-8}" y="{py+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{bv:.2f}</text>')

    for xv in [0, 500, 1000, 1500, 2000]:
        px = map_x(xv, x2, pw2)
        parts.append(f'<line x1="{px:.1f}" y1="{y2}" x2="{px:.1f}" y2="{y2+ph2}" stroke="#E2E8F0" stroke-width="0.8"/>')
        parts.append(f'<text x="{px:.1f}" y="{y2+ph2+17}" text-anchor="middle" font-size="10.5" fill="#475569">{xv}</text>')

    parts.append(f'<text x="{x2+pw2/2}" y="{y2+ph2+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(xlab)}</text>')
    parts.append(f'<text x="506" y="{y2+ph2/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 506 {y2+ph2/2})">{_esc(y2lab)}</text>')

    jby = map_y(j_ov["A1_brier"]["mean"], y2, ph2, bmin, bmax)
    parts.append(f'<line x1="{x2}" y1="{jby:.1f}" x2="{x2+pw2}" y2="{jby:.1f}" stroke="#64748B" stroke-width="1.3" stroke-dasharray="5,4"/>')

    for rows, col, dsh in [(ov, "#0F766E", ""), (nov, "#7C3AED", "5,3")]:
        pts = [(map_x(r["buffer"], x2, pw2), map_y(r["A1_brier"]["mean"], y2, ph2, bmin, bmax)) for r in rows]
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(f'<polyline points="{" ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>')
        for px, py in pts:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{col}" stroke="#FFF" stroke-width="1"/>')

    # Value callouts on Panel 2 endpoints
    ov0_b = ov[0]["A1_brier"]["mean"]
    ov2k_b = ov[-1]["A1_brier"]["mean"]
    parts.append(f'<text x="{map_x(0, x2, pw2)+10:.1f}" y="{map_y(ov0_b, y2, ph2, bmin, bmax)-8:.1f}" font-size="10.5" font-weight="700" fill="#0F766E">{ov0_b:.3f}</text>')
    parts.append(f'<text x="{map_x(2000, x2, pw2)-42:.1f}" y="{map_y(ov2k_b, y2, ph2, bmin, bmax)-18:.1f}" font-size="10.5" font-weight="700" fill="#0F766E">{ov2k_b:.3f}</text>')

    # Legend under Panel 2
    for idx, (lx, col, dsh, txt) in enumerate([
        (550, "#0F766E", "", leg_br_ov),
        (735, "#7C3AED", "5,3", leg_br_nov),
        (550, "#64748B", "4,3", leg_br_j),
    ]):
        ry = ly if idx < 2 else ly + 22
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(f'<line x1="{lx}" y1="{ry}" x2="{lx+22}" y2="{ry}" stroke="{col}" stroke-width="2.3"{da}/>')
        parts.append(f'<text x="{lx+28}" y="{ry+4}" font-size="10.5" fill="#1E293B">{_esc(txt)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_fig3_dynamics_and_rhythm(data: Dict[str, Any], lang: str = "zh") -> str:
    is_zh = lang == "zh"
    font = FONT_ZH if is_zh else FONT_EN

    tr_wd0 = data["experiment_2_trajectories"]["wd_0.0"]
    tr_wd4 = data["experiment_2_trajectories"]["wd_0.0001"]
    tr_rep = data["experiment_2_trajectories"]["non_overlap_buf1000"]

    nov_map = {r["buffer"]: r for r in data["experiment_1_dose_response"]["non_overlapping"]}
    rh_nov = data["experiment_3_rhythmic_wake_sleep"]["non_overlapping"]["buf_1000"]
    j_nov = data["joint_baselines"]["non_overlapping"]

    if is_zh:
        title = "圖 3｜非重疊特徵之權重修剪動力學（零權重衰減消融）與節奏式睡眠對照"
        p1_t = "(a) 學習任務 B 期間之 ||W_A|| 與 ||W_B|| 軌跡（不重疊特徵）"
        p2_t = "(b) 四種訓練範式對照（不重疊任務：舊 A / 新 B / 平均）"
        x1lab = "任務 B 訓練迭代次數（Epoch）"
        y1lab = "權重 L2 範數（||W||₂）"
        y2lab = "測試準確率（Test Accuracy）"
        l_wa0 = "||W_A||（無重播, wd=0.0）"
        l_wa4 = "||W_A||（無重播, wd=1e-4）"
        l_warep = "||W_A||（重播 buf=1000）"
        l_wb0 = "||W_B||（無重播, wd=0.0）"
        cats = ["無重播\n(buf=0)", "交錯重播\n(buf=1000)", "節奏睡眠\n(buf=1000)", "聯合訓練\n(Joint)"]
        l_bar_a, l_bar_b, l_bar_m = "舊任務 A", "新任務 B", "平均準確率"
    else:
        title = "Figure 3. Orthogonal Weight-Pruning Dynamics (Zero-WD Ablation) and Rhythmic Wake-Sleep Comparison"
        p1_t = "(a) Weight-Norm Trajectories During Task B (Non-Overlapping)"
        p2_t = "(b) Training Regime Comparison (Non-Overlapping Tasks)"
        x1lab = "Task B Training Epoch"
        y1lab = "Weight L2 Norm (||W||₂)"
        y2lab = "Test Accuracy"
        l_wa0 = "||W_A|| (No Replay, wd=0.0)"
        l_wa4 = "||W_A|| (No Replay, wd=1e-4)"
        l_warep = "||W_A|| (Replay buf=1000)"
        l_wb0 = "||W_B|| (No Replay, wd=0.0)"
        cats = ["No Replay\n(buf=0)", "Interleaved\n(buf=1000)", "Rhythmic\n(buf=1000)", "Joint\nBaseline"]
        l_bar_a, l_bar_b, l_bar_m = "Old Task A", "New Task B", "Average"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 460" width="980" height="460" style="background:#FFFFFF;font-family:{font};">',
        f'<text x="490" y="30" text-anchor="middle" font-size="16" font-weight="700" fill="#0F172A">{_esc(title)}</text>',
    ]

    # --- Panel 1 (left): trajectories ---
    x0, y0, pw, ph = 70.0, 75.0, 400.0, 270.0
    parts.append(f'<text x="{x0+pw/2}" y="60" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">{_esc(p1_t)}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>')

    ymax = 3.8
    def mx(ep: float) -> float:
        return x0 + (ep / 300.0) * pw
    def my(v: float) -> float:
        return y0 + ph - (v / ymax) * ph

    for yv in [0.0, 1.0, 2.0, 3.0, 3.5]:
        py = my(yv)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x0-8}" y="{py+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv:.1f}</text>')
    for xv in [0, 60, 120, 180, 240, 300]:
        px = mx(xv)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#E2E8F0" stroke-width="0.8"/>')
        parts.append(f'<text x="{px:.1f}" y="{y0+ph+17}" text-anchor="middle" font-size="10.5" fill="#475569">{xv}</text>')

    parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+38}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(x1lab)}</text>')
    parts.append(f'<text x="20" y="{y0+ph/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 20 {y0+ph/2})">{_esc(y1lab)}</text>')

    def draw_tr(tr, key, col, width=2.4, dash=""):
        pts = " ".join(f"{mx(r['epoch']):.1f},{my(r[key]):.1f}" for r in tr)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{width}"{da}/>')

    draw_tr(tr_wd0, "norm_wB", "#DC2626", 2.4, "")
    draw_tr(tr_rep, "norm_wA", "#059669", 2.5, "")
    draw_tr(tr_wd0, "norm_wA", "#1D4ED8", 2.6, "")
    draw_tr(tr_wd4, "norm_wA", "#F59E0B", 1.8, "5,3")

    # End callouts
    end_wa0 = tr_wd0[-1]["norm_wA"]
    end_wb0 = tr_wd0[-1]["norm_wB"]
    end_warep = tr_rep[-1]["norm_wA"]
    parts.append(f'<text x="{mx(300)-4:.1f}" y="{my(end_wb0)-7:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="#DC2626">{end_wb0:.2f}</text>')
    parts.append(f'<text x="{mx(300)-4:.1f}" y="{my(end_warep)-7:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="#059669">{end_warep:.2f}</text>')
    parts.append(f'<text x="{mx(300)-4:.1f}" y="{my(end_wa0)-7:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="#1D4ED8">{end_wa0:.2f} (-95%)</text>')

    ly = 408
    for idx, (lx, col, dsh, txt) in enumerate([
        (48, "#1D4ED8", "", l_wa0),
        (258, "#F59E0B", "5,3", l_wa4),
        (48, "#059669", "", l_warep),
        (258, "#DC2626", "", l_wb0),
    ]):
        ry = ly if idx < 2 else ly + 22
        da = f' stroke-dasharray="{dsh}"' if dsh else ""
        parts.append(f'<line x1="{lx}" y1="{ry}" x2="{lx+20}" y2="{ry}" stroke="{col}" stroke-width="2.4"{da}/>')
        parts.append(f'<text x="{lx+26}" y="{ry+4}" font-size="10.2" fill="#1E293B">{_esc(txt)}</text>')

    # --- Panel 2 (right): grouped bar chart ---
    x2, y2, pw2, ph2 = 552.0, 75.0, 396.0, 270.0
    parts.append(f'<text x="{x2+pw2/2}" y="60" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">{_esc(p2_t)}</text>')
    parts.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1"/>')

    def by_map(v: float) -> float:
        return y2 + ph2 - ((v - 0.40) / 0.65) * ph2

    for yv in [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
        py = by_map(yv)
        parts.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
        parts.append(f'<text x="{x2-8}" y="{py+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{yv:.2f}</text>')

    parts.append(f'<text x="504" y="{y2+ph2/2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 504 {y2+ph2/2})">{_esc(y2lab)}</text>')

    groups = [
        (nov_map[0]["A1_acc"]["mean"], nov_map[0]["B1_acc"]["mean"], nov_map[0]["avg_acc"]["mean"]),
        (nov_map[1000]["A1_acc"]["mean"], nov_map[1000]["B1_acc"]["mean"], nov_map[1000]["avg_acc"]["mean"]),
        (rh_nov["A1_acc"]["mean"], rh_nov["B1_acc"]["mean"], rh_nov["avg_acc"]["mean"]),
        (j_nov["A1_acc"]["mean"], j_nov["B1_acc"]["mean"], j_nov["avg_acc"]["mean"]),
    ]
    bar_colors = ["#2563EB", "#EF4444", "#0F766E"]
    gw = pw2 / len(groups)
    bw = 21.0
    gap = 4.0

    for g_idx, vals in enumerate(groups):
        cx = x2 + (g_idx + 0.5) * gw
        start_x = cx - (3 * bw + 2 * gap) / 2.0
        for b_idx, v in enumerate(vals):
            bx = start_x + b_idx * (bw + gap)
            by_top = by_map(v)
            bh = (y2 + ph2) - by_top
            parts.append(f'<rect x="{bx:.1f}" y="{by_top:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{bar_colors[b_idx]}"/>')
            parts.append(f'<text x="{bx+bw/2:.1f}" y="{by_top-4:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{bar_colors[b_idx]}">{v:.2f}</text>')
        lbl_lines = cats[g_idx].split("\n")
        for li, ltxt in enumerate(lbl_lines):
            parts.append(f'<text x="{cx:.1f}" y="{y2+ph2+16+li*14}" text-anchor="middle" font-size="10.2" fill="#334155">{_esc(ltxt)}</text>')

    for idx, (lx, col, txt) in enumerate([
        (585, "#2563EB", l_bar_a),
        (705, "#EF4444", l_bar_b),
        (825, "#0F766E", l_bar_m),
    ]):
        parts.append(f'<rect x="{lx}" y="{ly-6}" width="14" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly+4}" font-size="10.5" fill="#1E293B">{_esc(txt)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def rasterize_svg_to_png(svg_path: Path, png_path: Path, width: int = 1920, height: int = 1080) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        return
    with tempfile.TemporaryDirectory(prefix="svg2png_") as tmp:
        html_file = Path(tmp) / "render.html"
        svg_text = svg_path.read_text(encoding="utf-8")
        sized_svg = svg_text.replace("<svg ", f'<svg style="width:{width}px;height:{height}px;" ', 1)
        html_file.write_text(
            f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;overflow:hidden;">'
            f'<div style="width:{width}px;height:{height}px;display:flex;align-items:center;justify-content:center;">'
            f'{sized_svg}</div></body></html>',
            encoding="utf-8",
        )
        subprocess.run(
            [
                chrome, "--headless=new", "--no-sandbox", "--disable-gpu",
                f"--window-size={width},{height}",
                f"--screenshot={png_path}",
                html_file.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def generate_all_charts(results_path: Path, assets_dir: Path) -> List[Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assets_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    specs = [
        ("fig1_three_layer_architecture", build_fig1_architecture, (1920, 1080)),
        ("fig2_replay_dose_frontier", lambda lang: build_fig2_dose_response(data, lang), (1960, 920)),
        ("fig3_forgetting_dynamics_ablation", lambda lang: build_fig3_dynamics_and_rhythm(data, lang), (1960, 920)),
    ]
    for stem, builder, (w, h) in specs:
        for lang, suffix in [("zh", "ZH"), ("en", "EN")]:
            svg_p = assets_dir / f"{stem}_{suffix}.svg"
            png_p = assets_dir / f"{stem}_{suffix}.png"
            svg_p.write_text(builder(lang), encoding="utf-8")
            rasterize_svg_to_png(svg_p, png_p, width=w, height=h)
            generated.extend([svg_p, png_p])
    return generated
