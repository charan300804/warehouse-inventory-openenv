"""
Reproducible Side-by-Side Benchmark: Heuristic Baseline (baseline.py) vs PPO RL Policy (rl_agent.py).

Evaluates both policies across all 6 OpenEnv tasks (including multi-warehouse
distribution and multi-seed stochastic demand/supplier disruption episodes)
on Total Reward, Net Profit, Fill Rate, Over-Capacity Penalties, and Grader Score.

Usage:
    python evaluate_agents.py
    python evaluate_agents.py --seeds 42 43 44 45 46 --json
"""

import argparse
import json
from typing import Any, Dict, List

from baseline import HeuristicBaselineAgent
from environment import WarehouseEnv
from rl_agent import DEFAULT_CHECKPOINT_PATH, PPOAgent, train_ppo
from tasks import WarehouseGrader, create_tasks


def run_episode(agent: Any, task_id: str, seed: int = 42) -> Dict[str, float]:
    """Run one episode for a given agent and task."""
    tasks = {t.id: t for t in create_tasks()}
    task = tasks[task_id]
    env = WarehouseEnv(initial_state=task.initial_state, max_steps=task.max_steps, seed=seed)
    obs = env.reset()
    done = False
    total_reward = 0.0
    steps = 0

    while not done and steps < task.max_steps:
        action = agent.get_action(obs)
        obs, reward, done, _ = env.step(action)
        total_reward += reward
        steps += 1

    final_state = env.state()
    score = WarehouseGrader.grade(task, final_state)
    total_orders = max(len(task.initial_state.pending_orders), final_state.total_orders_seen)
    fill_rate = final_state.fulfilled_orders_count / total_orders if total_orders > 0 else 1.0

    return {
        "score": round(score, 4),
        "total_reward": round(total_reward, 2),
        "total_profit": round(final_state.total_profit, 2),
        "fill_rate": round(fill_rate * 100.0, 2),
        "over_capacity_penalties": round(final_state.over_capacity_penalties, 2),
        "fulfilled_orders": final_state.fulfilled_orders_count,
        "total_orders": total_orders,
        "steps": steps,
    }


def run_benchmark(stochastic_seeds: List[int] = None, train_if_missing: bool = True) -> Dict[str, Any]:
    """Compare HeuristicBaselineAgent vs PPOAgent across all tasks."""
    if stochastic_seeds is None:
        stochastic_seeds = [42, 43, 44, 45, 46]

    baseline_agent = HeuristicBaselineAgent()
    ppo_agent = PPOAgent()
    if not ppo_agent.load(DEFAULT_CHECKPOINT_PATH):
        if train_if_missing:
            ppo_agent, _ = train_ppo(episodes=360, save_path=DEFAULT_CHECKPOINT_PATH)
        else:
            raise FileNotFoundError(f"Checkpoint not found at {DEFAULT_CHECKPOINT_PATH}")

    tasks = create_tasks()
    comparison: List[Dict[str, Any]] = []

    for task in tasks:
        seeds = stochastic_seeds if task.initial_state.stochastic_mode else [42]

        for policy_name, agent in [("Heuristic Baseline", baseline_agent), ("PPO RL Policy", ppo_agent)]:
            runs = [run_episode(agent, task.id, seed=s) for s in seeds]
            n = len(runs)
            comparison.append({
                "task_id": task.id,
                "task_name": task.name,
                "difficulty": task.difficulty,
                "policy": policy_name,
                "episodes": n,
                "avg_reward": round(sum(r["total_reward"] for r in runs) / n, 2),
                "avg_profit": round(sum(r["total_profit"] for r in runs) / n, 2),
                "fill_rate_pct": round(sum(r["fill_rate"] for r in runs) / n, 2),
                "over_cap_penalty": round(sum(r["over_capacity_penalties"] for r in runs) / n, 2),
                "grader_score": round(sum(r["score"] for r in runs) / n, 4),
            })

    summary: Dict[str, Dict[str, float]] = {}
    for policy_name in ("Heuristic Baseline", "PPO RL Policy"):
        rows = [r for r in comparison if r["policy"] == policy_name]
        n = len(rows)
        summary[policy_name] = {
            "mean_reward": round(sum(r["avg_reward"] for r in rows) / n, 2),
            "mean_profit": round(sum(r["avg_profit"] for r in rows) / n, 2),
            "mean_fill_rate_pct": round(sum(r["fill_rate_pct"] for r in rows) / n, 2),
            "mean_over_cap_penalty": round(sum(r["over_cap_penalty"] for r in rows) / n, 2),
            "mean_grader_score": round(sum(r["grader_score"] for r in rows) / n, 4),
        }

    return {"per_task": comparison, "summary": summary}


def print_table(report: Dict[str, Any]) -> None:
    print("\n=== Warehouse OpenEnv Benchmark: Heuristic Baseline vs PPO RL Policy ===")
    header = (
        f"{'Task':<8} {'Difficulty':<8} {'Policy':<20} "
        f"{'Reward':>10} {'Profit($)':>10} {'Fill(%)':>8} {'OverCap($)':>11} {'Score':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in report["per_task"]:
        print(
            f"{row['task_id']:<8} {row['difficulty']:<8} {row['policy']:<20} "
            f"{row['avg_reward']:>10.2f} {row['avg_profit']:>10.2f} "
            f"{row['fill_rate_pct']:>7.2f}% {row['over_cap_penalty']:>11.2f} {row['grader_score']:>8.4f}"
        )
    print("-" * len(header))
    for policy, stats in report["summary"].items():
        print(
            f"{'MEAN':<8} {'All':<8} {policy:<20} "
            f"{stats['mean_reward']:>10.2f} {stats['mean_profit']:>10.2f} "
            f"{stats['mean_fill_rate_pct']:>7.2f}% {stats['mean_over_cap_penalty']:>11.2f} {stats['mean_grader_score']:>8.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Heuristic Baseline vs PPO RL Policy")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="Seeds for stochastic task_6.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of formatted table.")
    args = parser.parse_args()

    report = run_benchmark(stochastic_seeds=args.seeds)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_table(report)


if __name__ == "__main__":
    main()
