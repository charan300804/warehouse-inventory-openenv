from baseline import evaluate_heuristic_local
from dashboard import run_replay_episode
from environment import WarehouseEnv
from rl_agent import FEATURE_DIM, NUM_ACTIONS, PPOAgent, extract_features, resolve_macro_actions
from tasks import create_tasks


def test_heuristic_baseline_runs_all_tasks():
    results = evaluate_heuristic_local(seed=42)
    assert len(results) == 6
    for task_id, metrics in results.items():
        assert 0.0 <= metrics["score"] <= 1.0
        assert 0.0 <= metrics["fill_rate"] <= 1.0
        assert metrics["steps"] > 0


def test_ppo_features_masks_and_inference():
    agent = PPOAgent()
    for task in create_tasks():
        env = WarehouseEnv(initial_state=task.initial_state, max_steps=task.max_steps, seed=42)
        obs = env.reset()
        feats = extract_features(obs)
        assert feats.shape == (FEATURE_DIM,)
        actions, mask = resolve_macro_actions(obs)
        assert len(actions) == NUM_ACTIONS
        assert mask[0] == 1.0  # WAIT is always valid
        chosen = agent.get_action(obs, deterministic=True)
        assert chosen is not None


def test_dashboard_replay_runner():
    heur_replay = run_replay_episode("task_1", policy_name="Heuristic Baseline", seed=42)
    assert heur_replay["score"] > 0.9
    assert len(heur_replay["snapshots"]) >= 2

    ppo_replay = run_replay_episode("task_5", policy_name="PPO RL Policy", seed=42)
    assert "total_profit" in ppo_replay
    assert len(ppo_replay["snapshots"]) >= 2
