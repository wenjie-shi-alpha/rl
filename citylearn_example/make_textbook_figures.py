"""\
Generate textbook-ready figures for the CityLearn-inspired RL demo.

This script is designed for writing教材/讲义：
- 输出干净、可排版的 PNG（300dpi）
- 基于 artifacts/demo_simple_last_run.json（若存在）
- 若 artifacts 不存在，也可以仅加载 checkpoint 进行评估与仿真

Figures (default output under ./plots):
- textbook_learning_curve.png
- textbook_metrics.png
- textbook_ts_price.png
- textbook_ts_temperature.png
- textbook_ts_cumcost.png

Usage:
  python make_textbook_figures.py \
    --artifact artifacts/demo_simple_last_run.json \
    --checkpoint checkpoints/demo_sac.pt
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse env + agent implementations from demo
from demo_simple import SACAgent, RuleBasedController, SimpleBuildingEnv, evaluate_agent


@dataclass(frozen=True)
class RunData:
    config: dict[str, Any]
    baseline_metrics: dict[str, Any]
    sac_metrics: dict[str, Any]
    history: dict[str, Any]


def _maybe_load_artifact(path: str | None) -> RunData | None:
    if not path:
        return None
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return RunData(
        config=payload.get("config", {}),
        baseline_metrics=payload.get("baseline_metrics", {}),
        sac_metrics=payload.get("sac_metrics", {}),
        history=payload.get("history", {}),
    )


def _set_textbook_style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            # Prefer Chinese-capable fonts; Matplotlib will fall back if unavailable.
            # Note: On Ubuntu, fonts-noto-cjk typically exposes family names like
            # "Noto Sans CJK JP/HK/KR/TC" and "Noto Serif CJK SC".
            "font.sans-serif": [
                "Noto Sans CJK JP",
                "Noto Sans CJK HK",
                "Noto Sans CJK KR",
                "Noto Sans CJK TC",
                "Noto Serif CJK SC",
                "Noto Serif CJK TC",
                "Source Han Sans SC",
                "SimHei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def plot_learning_curve(history: dict[str, Any], baseline_cost: float | None, out_path: str):
    rewards = np.asarray(history.get("rewards", []), dtype=float)
    costs = np.asarray(history.get("costs", []), dtype=float)
    discomforts = np.asarray(history.get("discomforts", []), dtype=float)

    if rewards.size == 0 and costs.size == 0:
        return False

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.2))
    x = np.arange(1, max(rewards.size, costs.size, discomforts.size) + 1)

    # Prefer plotting cost (more intuitive for textbooks)
    if costs.size:
        ax.plot(x[: costs.size], costs, color="#C0392B", alpha=0.25, linewidth=1.0, label="每轮电费")
        w = min(10, costs.size)
        if w >= 2:
            sm = np.convolve(costs, np.ones(w) / w, mode="valid")
            ax.plot(np.arange(w, costs.size + 1), sm, color="#C0392B", linewidth=2.0, label=f"电费滑动平均（窗口={w}）")

    if baseline_cost is not None:
        ax.axhline(float(baseline_cost), color="black", linestyle="--", linewidth=1.5, label="Baseline（规则控制）")

    ax.set_title("训练过程：每轮电费随训练轮数变化", pad=10)
    ax.set_xlabel("训练轮数（Episode）")
    ax.set_ylabel("电费（$）")
    # Put legend below the axes to avoid covering title/curves.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    # Reserve space at the bottom for the legend.
    fig.subplots_adjust(bottom=0.24, top=0.90)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_metrics(baseline: dict[str, Any], sac: dict[str, Any], out_path: str):
    labels = ["电费（$）", "舒适度违规", "峰值负荷（kW）"]
    b = [
        float(baseline.get("cost_mean", 0.0)),
        float(baseline.get("discomfort_mean", 0.0)),
        float(baseline.get("peak_mean", 0.0)),
    ]
    s = [
        float(sac.get("cost_mean", 0.0)),
        float(sac.get("discomfort_mean", 0.0)),
        float(sac.get("peak_mean", 0.0)),
    ]

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    width = 0.36

    ax.bar(x - width / 2, b, width, label="Baseline（规则控制）", color="#7F8C8D", alpha=0.85)
    ax.bar(x + width / 2, s, width, label="SAC（强化学习）", color="#2E7D32", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("最终评估指标对比（均值）", pad=10)
    # Put legend below to avoid overlapping the title and bars.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    # annotate values (keep concise)
    for i, (bv, sv) in enumerate(zip(b, s)):
        ax.text(i - width / 2, bv, f"{bv:.2f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + width / 2, sv, f"{sv:.2f}", ha="center", va="bottom", fontsize=9)

    # Reserve space at the bottom for the legend.
    fig.subplots_adjust(bottom=0.26, top=0.90)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _rollout_timeseries(agent, num_hours: int, seed: int, deterministic: bool) -> dict[str, np.ndarray]:
    env = SimpleBuildingEnv(num_hours=num_hours)
    state = env.reset(seed=seed)

    temps = []
    outdoor = []
    price = []
    soc = []
    grid = []
    cost = []

    while True:
        action = agent.select_action(state, deterministic=deterministic)
        next_state, _reward, done, info = env.step(action)
        temps.append(float(info["indoor_temp"]))
        outdoor.append(float(info["outdoor_temp"]))
        price.append(float(info["price"]))
        soc.append(float(info["battery_soc"]))
        grid.append(float(info["grid_power"]))
        cost.append(float(info["cost"]))
        state = next_state
        if done:
            break

    return {
        "temp": np.asarray(temps),
        "outdoor": np.asarray(outdoor),
        "price": np.asarray(price),
        "soc": np.asarray(soc),
        "grid": np.asarray(grid),
        "cost": np.asarray(cost),
        "cost_cum": np.cumsum(np.asarray(cost)),
    }


def _add_day_separators(ax: plt.Axes, days: int):
    for d in range(1, int(days)):
        xday = d * 24
        ax.axvline(xday, color="black", linestyle=":", linewidth=0.8, alpha=0.22)


def plot_timeseries_split(sac_agent, baseline_agent, days: int, seed: int, out_dir: str):
    """Generate three separate journal-style figures (price / temperature / cumulative cost).

    We intentionally split them to avoid legend ambiguity (e.g. same color used for different
    physical quantities across subplots) and to satisfy publication-style layout constraints.
    """

    hours = int(days) * 24

    # Same seed => same external disturbances (because each env has its own RNG)
    sac = _rollout_timeseries(sac_agent, num_hours=hours, seed=seed, deterministic=True)
    base = _rollout_timeseries(baseline_agent, num_hours=hours, seed=seed, deterministic=True)

    t = np.arange(hours)

    # Consistent, policy-centric color mapping across all figures.
    c_baseline = "#7F8C8D"  # gray
    c_sac = "#C0392B"  # red
    c_outdoor = "#2980B9"  # blue
    c_price = "#F39C12"  # orange
    c_comfort = "#2ECC71"  # green

    os.makedirs(out_dir or ".", exist_ok=True)

    # (A) Price
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.4))
    ax.plot(t, sac["price"], color=c_price, linewidth=1.8)
    ax.set_title(f"电价轨迹（{days}天，seed={seed}）", pad=10)
    ax.set_ylabel("电价（$/kWh）")
    ax.set_xlabel("小时（Hour）")
    _add_day_separators(ax, days)
    fig.subplots_adjust(top=0.86)
    out_price = os.path.join(out_dir, "textbook_ts_price.png")
    fig.savefig(out_price, bbox_inches="tight")
    plt.close(fig)

    # (B) Temperature + comfort
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.8))
    ax.plot(t, sac["outdoor"], color=c_outdoor, linestyle="--", linewidth=1.2, alpha=0.85, label="室外温度")
    ax.plot(t, base["temp"], color=c_baseline, linewidth=1.5, label="Baseline：室内温度")
    ax.plot(t, sac["temp"], color=c_sac, linewidth=1.8, label="SAC：室内温度")
    ax.fill_between(t, 20, 24, color=c_comfort, alpha=0.12, label="舒适区间（20–24°C）")
    ax.set_title(f"室内温度与舒适区间（{days}天，seed={seed}）", pad=10)
    ax.set_ylabel("温度（°C）")
    ax.set_xlabel("小时（Hour）")
    _add_day_separators(ax, days)
    # Legend outside-right to avoid occluding data (journal style).
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.subplots_adjust(right=0.78, top=0.86)
    out_temp = os.path.join(out_dir, "textbook_ts_temperature.png")
    fig.savefig(out_temp, bbox_inches="tight")
    plt.close(fig)

    # (C) Cumulative cost
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.6))
    ax.plot(t, base["cost_cum"], color=c_baseline, linewidth=1.9, label=f"Baseline：累计电费 ${base['cost_cum'][-1]:.2f}")
    ax.plot(t, sac["cost_cum"], color=c_sac, linewidth=2.1, label=f"SAC：累计电费 ${sac['cost_cum'][-1]:.2f}")
    ax.set_title(f"累计电费对比（{days}天，seed={seed}）", pad=10)
    ax.set_ylabel("累计电费（$）")
    ax.set_xlabel("小时（Hour）")
    _add_day_separators(ax, days)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.subplots_adjust(right=0.78, top=0.86)
    out_cost = os.path.join(out_dir, "textbook_ts_cumcost.png")
    fig.savefig(out_cost, bbox_inches="tight")
    plt.close(fig)

    return {
        "baseline_cost": float(base["cost_cum"][-1]),
        "sac_cost": float(sac["cost_cum"][-1]),
        "out_price": out_price,
        "out_temp": out_temp,
        "out_cost": out_cost,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=str, default="artifacts/demo_simple_last_run.json")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/demo_sac.pt")
    parser.add_argument("--out_dir", type=str, default="plots")
    parser.add_argument("--eval_hours", type=int, default=168)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--rollout_days", type=int, default=7)
    parser.add_argument("--rollout_seed", type=int, default=999)
    args = parser.parse_args()

    _set_textbook_style()

    run = _maybe_load_artifact(args.artifact)

    # Load SAC agent from checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_probe = SimpleBuildingEnv(num_hours=24)
    sac_agent = SACAgent(env_probe.state_dim, env_probe.action_dim, device=device)
    sac_agent.load(args.checkpoint)

    baseline_agent = RuleBasedController()

    # If artifact missing, compute metrics quickly
    if run is None:
        baseline_metrics = evaluate_agent(baseline_agent, SimpleBuildingEnv, num_hours=args.eval_hours, episodes=args.eval_episodes)
        sac_metrics = evaluate_agent(sac_agent, SimpleBuildingEnv, num_hours=args.eval_hours, episodes=args.eval_episodes)
        history = {}
    else:
        baseline_metrics = run.baseline_metrics
        sac_metrics = run.sac_metrics
        history = run.history

    out_learning = os.path.join(args.out_dir, "textbook_learning_curve.png")
    out_metrics = os.path.join(args.out_dir, "textbook_metrics.png")
    # Split timeseries into three separate figures (journal-friendly, avoids legend ambiguity).
    # - textbook_ts_price.png
    # - textbook_ts_temperature.png
    # - textbook_ts_cumcost.png

    plot_metrics(baseline_metrics, sac_metrics, out_metrics)
    ts_out = plot_timeseries_split(
        sac_agent,
        baseline_agent,
        days=args.rollout_days,
        seed=args.rollout_seed,
        out_dir=args.out_dir,
    )
    plot_learning_curve(history, baseline_cost=float(baseline_metrics.get("cost_mean", 0.0)), out_path=out_learning)

    print("Saved:")
    print(" -", out_metrics)
    print(" -", ts_out["out_price"])
    print(" -", ts_out["out_temp"])
    print(" -", ts_out["out_cost"])
    if os.path.exists(out_learning):
        print(" -", out_learning)


if __name__ == "__main__":
    main()
