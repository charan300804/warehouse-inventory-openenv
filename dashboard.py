"""
Visual Replay & Analytics Dashboard for Warehouse Inventory Management OpenEnv.

Inspect daily inventory decisions, cash flow, volumetric capacity usage,
multi-warehouse balancing, and stochastic disruption events.

Launch:
    streamlit run dashboard.py
"""

from typing import Any, Dict

from baseline import HeuristicBaselineAgent
from environment import WarehouseEnv
from rl_agent import DEFAULT_CHECKPOINT_PATH, PPOAgent, train_ppo
from tasks import WarehouseGrader, create_tasks


def run_replay_episode(task_id: str, policy_name: str = "PPO RL Policy", seed: int = 42) -> Dict[str, Any]:
    """Run an episode and collect step-by-step snapshots for visual replay."""
    tasks = {t.id: t for t in create_tasks()}
    if task_id not in tasks:
        raise ValueError(f"Unknown task_id: {task_id}")
    task = tasks[task_id]

    if policy_name == "PPO RL Policy":
        agent: Any = PPOAgent()
        if not agent.load(DEFAULT_CHECKPOINT_PATH):
            agent, _ = train_ppo(episodes=240, save_path=DEFAULT_CHECKPOINT_PATH)
    elif policy_name == "Heuristic Baseline":
        agent = HeuristicBaselineAgent()
    else:
        raise ValueError(f"Unknown policy_name: {policy_name}")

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
    fill_rate = (final_state.fulfilled_orders_count / total_orders * 100.0) if total_orders > 0 else 100.0

    return {
        "task_id": task.id,
        "task_name": task.name,
        "difficulty": task.difficulty,
        "policy": policy_name,
        "score": score,
        "total_reward": round(total_reward, 2),
        "total_profit": round(final_state.total_profit, 2),
        "target_profit": task.target_profit,
        "fill_rate_pct": round(fill_rate, 2),
        "fulfilled_orders": final_state.fulfilled_orders_count,
        "expired_orders": final_state.expired_orders_count,
        "total_orders": total_orders,
        "over_capacity_penalties": round(final_state.over_capacity_penalties, 2),
        "storage_costs": round(final_state.storage_costs, 2),
        "final_balance": round(final_state.balance, 2),
        "snapshots": final_state.step_snapshots,
        "history": final_state.history,
    }


def render_dashboard() -> None:
    """Render the Streamlit replay and benchmark inspection UI."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Warehouse OpenEnv Replay Dashboard", layout="wide")
    st.title("Warehouse Inventory OpenEnv — Replay & Analytics Dashboard")
    st.caption("Inspect daily inventory decisions, cash flow, volumetric capacity usage, and disruption resilience.")

    tasks = create_tasks()
    task_map = {f"{t.id} — {t.name} ({t.difficulty})": t.id for t in tasks}

    with st.sidebar:
        st.header("Simulation Controls")
        selected_label = st.selectbox("Task", list(task_map.keys()), index=4)
        task_id = task_map[selected_label]
        policy_choice = st.radio(
            "Policy",
            ["Compare Both", "PPO RL Policy", "Heuristic Baseline"],
            index=0,
        )
        seed = int(st.number_input("Stochastic Seed", min_value=0, max_value=10000, value=42, step=1))

    if policy_choice == "Compare Both":
        ppo_run = run_replay_episode(task_id, "PPO RL Policy", seed=seed)
        heur_run = run_replay_episode(task_id, "Heuristic Baseline", seed=seed)

        st.subheader(f"Policy Comparison: {ppo_run['task_name']} ({ppo_run['difficulty']})")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("PPO Grader Score", f"{ppo_run['score']:.4f}", f"{ppo_run['score'] - heur_run['score']:+.4f} vs Heuristic")
        col2.metric("PPO Net Profit", f"${ppo_run['total_profit']:.2f}", f"${ppo_run['total_profit'] - heur_run['total_profit']:+.2f}")
        col3.metric("PPO Fill Rate", f"{ppo_run['fill_rate_pct']:.1f}%", f"{ppo_run['fill_rate_pct'] - heur_run['fill_rate_pct']:+.1f}%")
        col4.metric("PPO Over-Cap Penalty", f"${ppo_run['over_capacity_penalties']:.2f}", f"${ppo_run['over_capacity_penalties'] - heur_run['over_capacity_penalties']:+.2f}", delta_color="inverse")
        col5.metric("PPO Final Balance", f"${ppo_run['final_balance']:.2f}")

        comp_df = pd.DataFrame([
            {
                "Policy": "Heuristic Baseline",
                "Grader Score": heur_run["score"],
                "Total Reward": heur_run["total_reward"],
                "Net Profit ($)": heur_run["total_profit"],
                "Fill Rate (%)": heur_run["fill_rate_pct"],
                "Over-Cap Penalty ($)": heur_run["over_capacity_penalties"],
                "Storage Cost ($)": heur_run["storage_costs"],
            },
            {
                "Policy": "PPO RL Policy",
                "Grader Score": ppo_run["score"],
                "Total Reward": ppo_run["total_reward"],
                "Net Profit ($)": ppo_run["total_profit"],
                "Fill Rate (%)": ppo_run["fill_rate_pct"],
                "Over-Cap Penalty ($)": ppo_run["over_capacity_penalties"],
                "Storage Cost ($)": ppo_run["storage_costs"],
            },
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        replay_target = st.radio("Inspect Episode Trace", ["PPO RL Policy", "Heuristic Baseline"], horizontal=True)
        run_data = ppo_run if replay_target == "PPO RL Policy" else heur_run
    else:
        run_data = run_replay_episode(task_id, policy_choice, seed=seed)
        st.subheader(f"{run_data['policy']} — {run_data['task_name']} ({run_data['difficulty']})")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Grader Score", f"{run_data['score']:.4f}")
        c2.metric("Net Profit", f"${run_data['total_profit']:.2f}")
        c3.metric("Fill Rate", f"{run_data['fill_rate_pct']:.1f}%")
        c4.metric("Over-Cap Penalty", f"${run_data['over_capacity_penalties']:.2f}")
        c5.metric("Final Balance", f"${run_data['final_balance']:.2f}")

    snapshots = run_data["snapshots"]
    df = pd.DataFrame(snapshots)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Cash Flow & Net Profit Over Steps**")
        st.line_chart(df.set_index("step")[["balance", "total_profit", "total_revenue"]])

    with c_right:
        st.markdown("**Volumetric Capacity Usage (cu)**")
        st.line_chart(df.set_index("step")[["occupancy", "capacity"]])

    # Inventory trajectory
    inv_rows = []
    for snap in snapshots:
        inv = snap.get("inventory", {})
        inv_rows.append({
            "step": snap["step"],
            "widget_a": inv.get("widget_a", 0),
            "widget_b": inv.get("widget_b", 0),
            "widget_c": inv.get("widget_c", 0),
        })
    st.markdown("**Aggregate Inventory Levels (Units)**")
    st.area_chart(pd.DataFrame(inv_rows).set_index("step"))

    # Step replay slider
    st.divider()
    st.subheader("Step-by-Step Decision Replay")
    max_idx = max(0, len(snapshots) - 1)
    step_idx = st.slider("Select Step", min_value=0, max_value=max_idx, value=0)
    snap = snapshots[step_idx]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Day", snap["day"])
    s2.metric("Step Reward", f"{snap['reward']:+.2f}")
    s3.metric("Occupancy / Cap", f"{snap['occupancy']:.1f} / {snap['capacity']:.1f} cu")
    s4.metric("Pending / In-Transit", f"{snap['pending_orders']} / {snap['upcoming_deliveries']}")

    st.info(f"**Action:** `{snap['action']}` — {snap['message']}")
    if snap["active_events"]:
        st.warning(f"Active Events: {', '.join(snap['active_events'])}")

    with st.expander("Full Step-by-Step Table"):
        display_cols = [
            "step", "day", "action", "reward", "balance", "total_profit",
            "occupancy", "capacity", "pending_orders", "over_capacity_penalty", "message",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    with st.expander("Raw Environment History Log"):
        st.text("\n".join(run_data["history"]))


if __name__ == "__main__":
    render_dashboard()
