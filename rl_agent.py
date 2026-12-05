"""
Trainable & Evaluatable PPO (Proximal Policy Optimization) RL Agent
for the Warehouse Inventory Management OpenEnv.

Zero external API keys required. Uses PyTorch Actor-Critic with invalid-action
masking over strategic logistics macro-actions supporting single-warehouse,
multi-warehouse, and stochastic disruption episodes.

Usage:
    # Train PPO policy and save checkpoint:
    python rl_agent.py --train --episodes 360

    # Evaluate saved checkpoint (or train if missing):
    python rl_agent.py --eval
"""

import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from environment import WarehouseEnv
from models import Action, ActionType, EventType, Observation, Order
from tasks import WarehouseGrader, create_tasks

DEFAULT_CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "ppo_warehouse.pt")
PRODUCT_IDS = ("widget_a", "widget_b", "widget_c")
NUM_ACTIONS = 9
FEATURE_DIM = 32


def _get_hub_stock(obs: Observation, pid: str, wh: Optional[str]) -> int:
    if obs.warehouses and wh:
        return obs.warehouses.get(wh, {}).get(pid, 0)
    return obs.inventory.get(pid, 0)


def _get_hub_in_transit(obs: Observation, pid: str, wh: Optional[str]) -> int:
    if obs.warehouses and wh:
        return sum(d.quantity for d in obs.upcoming_deliveries if d.product_id == pid and d.warehouse_id == wh)
    return sum(d.quantity for d in obs.upcoming_deliveries if d.product_id == pid)


def _get_hub_capacity_stats(obs: Observation, wh: Optional[str]) -> Tuple[float, float, float]:
    """Return (capacity, current_occupancy, in_transit_volume) for the target hub."""
    if obs.warehouses and wh:
        cap = obs.warehouse_capacities.get(wh, obs.warehouse_capacity)
        occ = obs.warehouse_occupancies.get(wh, 0.0)
        in_transit_vol = sum(
            d.quantity * WarehouseEnv.PRODUCTS[d.product_id].volume
            for d in obs.upcoming_deliveries
            if d.warehouse_id == wh and d.product_id in WarehouseEnv.PRODUCTS
        )
        return cap, occ, in_transit_vol

    in_transit_vol = sum(
        d.quantity * WarehouseEnv.PRODUCTS[d.product_id].volume
        for d in obs.upcoming_deliveries
        if d.product_id in WarehouseEnv.PRODUCTS
    )
    return obs.warehouse_capacity, obs.current_occupancy, in_transit_vol


def _find_feasible_orders(obs: Observation) -> List[Tuple[Order, Optional[str]]]:
    """Return list of (order, fulfillment_warehouse_id) that can be fulfilled now."""
    feasible: List[Tuple[Order, Optional[str]]] = []
    for order in obs.pending_orders:
        if obs.warehouses:
            if order.warehouse_id:
                if obs.warehouses.get(order.warehouse_id, {}).get(order.product_id, 0) >= order.quantity:
                    feasible.append((order, order.warehouse_id))
            else:
                best_wh = None
                best_stock = -1
                for wh, inv in obs.warehouses.items():
                    st = inv.get(order.product_id, 0)
                    if st >= order.quantity and st > best_stock:
                        best_wh = wh
                        best_stock = st
                if best_wh is not None:
                    feasible.append((order, best_wh))
        else:
            if obs.inventory.get(order.product_id, 0) >= order.quantity:
                feasible.append((order, None))
    return feasible


def _find_transfer_candidate(obs: Observation) -> Optional[Tuple[str, int, str, str]]:
    """Find (product_id, qty, src_wh, dst_wh) if a hub has surplus that resolves another hub's deficit."""
    if not obs.warehouses or len(obs.warehouses) < 2:
        return None

    sorted_orders = sorted(obs.pending_orders, key=lambda o: (o.deadline, -(o.price_per_unit * o.quantity)))
    for order in sorted_orders:
        dst = order.warehouse_id
        if not dst or dst not in obs.warehouses:
            continue
        dst_stock = obs.warehouses[dst].get(order.product_id, 0)
        if dst_stock >= order.quantity:
            continue
        needed = order.quantity - dst_stock

        # Compute reserved stock at every other hub for its own earlier/equal orders
        for src, inv in obs.warehouses.items():
            if src == dst:
                continue
            src_stock = inv.get(order.product_id, 0)
            if src_stock <= 0:
                continue
            own_demand = sum(
                o.quantity
                for o in obs.pending_orders
                if o.warehouse_id == src and o.product_id == order.product_id and o.deadline <= order.deadline
            )
            surplus = src_stock - own_demand
            if surplus > 0:
                qty = min(needed, surplus)
                fee = 1.0 + 0.25 * qty
                if obs.balance >= fee:
                    return order.product_id, qty, src, dst
    return None


def extract_features(obs: Observation) -> np.ndarray:
    """Convert an Observation into a fixed-size normalized float32 feature vector."""
    feats = np.zeros(FEATURE_DIM, dtype=np.float32)
    feasible = _find_feasible_orders(obs)
    feasible_ids = {o.id for o, _ in feasible}
    unfeasible = [o for o in obs.pending_orders if o.id not in feasible_ids]

    cap = max(obs.warehouse_capacity, 1.0)
    max_wh_ratio = obs.current_occupancy / cap
    if obs.warehouses and obs.warehouse_capacities:
        ratios = [
            obs.warehouse_occupancies.get(wh, 0.0) / max(obs.warehouse_capacities.get(wh, 1.0), 1.0)
            for wh in obs.warehouses
        ]
        max_wh_ratio = max(ratios) if ratios else max_wh_ratio

    feats[0] = obs.day / 60.0
    feats[1] = np.clip(obs.balance / 3000.0, -1.0, 5.0)
    feats[2] = np.clip(obs.current_occupancy / cap, 0.0, 3.0)
    feats[3] = np.clip(max_wh_ratio, 0.0, 3.0)
    feats[4] = np.clip((cap - obs.current_occupancy) / cap, -1.0, 1.0)
    feats[5] = len(obs.pending_orders) / 10.0
    feats[6] = len(obs.upcoming_deliveries) / 10.0
    feats[7] = len(feasible) / 10.0
    feats[8] = min((o.deadline - obs.day for o, _ in feasible), default=20) / 20.0
    feats[9] = min((o.deadline - obs.day for o in unfeasible), default=20) / 20.0
    feats[10] = 1.0 if any(e.type in (EventType.SUPPLIER_DISRUPTION, EventType.DELIVERY_DELAY) for e in obs.active_events) else 0.0
    feats[11] = 1.0 if any(e.type == EventType.DEMAND_SPIKE for e in obs.active_events) else 0.0
    feats[12] = 1.0 if any(e.type == EventType.WAREHOUSE_INCIDENT for e in obs.active_events) else 0.0
    feats[13] = 1.0 if len(obs.warehouses) > 1 else 0.0
    feats[14] = 1.0 if _find_transfer_candidate(obs) is not None else 0.0

    for idx, pid in enumerate(PRODUCT_IDS):
        prod = WarehouseEnv.PRODUCTS[pid]
        stock = obs.inventory.get(pid, 0)
        demanded = sum(o.quantity for o in obs.pending_orders if o.product_id == pid)
        in_transit = sum(d.quantity for d in obs.upcoming_deliveries if d.product_id == pid)
        deficit = max(0, demanded - stock - in_transit)

        feats[15 + idx * 2] = stock / 20.0
        feats[16 + idx * 2] = deficit / 20.0
        feats[21 + idx] = in_transit / 20.0
        feats[24 + idx] = 1.0 if (obs.warehouse_capacity - obs.current_occupancy >= prod.volume and obs.balance >= prod.base_cost) else 0.0

        pid_orders = [o for o in unfeasible if o.product_id == pid]
        if pid_orders:
            earliest = min(pid_orders, key=lambda o: o.deadline)
            feats[27 + idx] = np.clip((earliest.deadline - obs.day) / max(prod.lead_time, 1), -1.0, 4.0)
        else:
            feats[27 + idx] = 0.0

    feats[30] = 1.0 if max_wh_ratio > 1.0 else 0.0
    feats[31] = np.clip(obs.total_profit / 3000.0, -2.0, 4.0)
    return feats


def _select_reorder_for_order(
    obs: Observation,
    order: Order,
    strict_in_transit_cap: bool,
    allow_pipeline: bool = False,
    batch_all_pending: bool = False,
) -> Optional[Action]:
    """Compute a valid REORDER_STOCK action for an unfulfilled order."""
    pid = order.product_id
    prod = WarehouseEnv.PRODUCTS[pid]
    wh = order.warehouse_id
    if obs.warehouses and not wh:
        wh = min(obs.warehouses.keys(), key=lambda w: obs.warehouse_occupancies.get(w, 0.0))

    on_hand = _get_hub_stock(obs, pid, wh)
    in_transit = _get_hub_in_transit(obs, pid, wh)

    if batch_all_pending:
        total_needed = sum(
            o.quantity for o in obs.pending_orders
            if o.product_id == pid and (not obs.warehouses or o.warehouse_id in (None, wh))
        )
    else:
        total_needed = order.quantity

    deficit = total_needed - (on_hand + in_transit)
    if deficit <= 0 and allow_pipeline:
        # Check total pending demand for this product across all orders at this hub
        all_demanded = sum(
            o.quantity for o in obs.pending_orders
            if o.product_id == pid and (not obs.warehouses or o.warehouse_id in (None, wh))
        )
        deficit = all_demanded - (on_hand + in_transit)

    if deficit <= 0:
        return None

    cap, occ, in_transit_vol = _get_hub_capacity_stats(obs, wh)
    used_vol = occ + in_transit_vol if strict_in_transit_cap else occ
    free_vol = max(0.0, cap - used_vol)
    max_by_cap = int(free_vol // prod.volume)
    max_by_cash = int(obs.balance // prod.base_cost)
    qty = min(deficit, max_by_cap, max_by_cash)

    if qty <= 0:
        return None
    return Action(action_type=ActionType.REORDER_STOCK, product_id=pid, quantity=qty, warehouse_id=wh)


def resolve_macro_actions(obs: Observation) -> Tuple[List[Optional[Action]], np.ndarray]:
    """
    Map each macro-action index [0..NUM_ACTIONS-1] to a concrete Action or None,
    returning (actions_list, valid_mask).
    """
    actions: List[Optional[Action]] = [None] * NUM_ACTIONS
    actions[0] = Action(action_type=ActionType.WAIT)

    feasible = _find_feasible_orders(obs)
    feasible_ids = {o.id for o, _ in feasible}
    unfeasible = sorted(
        [o for o in obs.pending_orders if o.id not in feasible_ids],
        key=lambda o: (o.deadline, -(o.price_per_unit * o.quantity)),
    )

    # 1: Fulfill most urgent feasible order
    if feasible:
        urgent_order, urgent_wh = min(feasible, key=lambda pair: (pair[0].deadline, -(pair[0].price_per_unit * pair[0].quantity)))
        actions[1] = Action(action_type=ActionType.FULFILL_ORDER, order_id=urgent_order.id, warehouse_id=urgent_wh)

        # 2: Fulfill highest-value feasible order
        val_order, val_wh = max(feasible, key=lambda pair: (pair[0].price_per_unit * pair[0].quantity, -pair[0].deadline))
        actions[2] = Action(action_type=ActionType.FULFILL_ORDER, order_id=val_order.id, warehouse_id=val_wh)

    # 3: Transfer stock between hubs to cover deficit
    transfer = _find_transfer_candidate(obs)
    if transfer is not None:
        pid, qty, src, dst = transfer
        actions[3] = Action(
            action_type=ActionType.TRANSFER_STOCK,
            product_id=pid,
            quantity=qty,
            warehouse_id=src,
            target_warehouse_id=dst,
        )

    # 4..7: Reorder strategies for unfulfillable orders
    for order in unfeasible:
        if actions[4] is None:
            actions[4] = _select_reorder_for_order(obs, order, strict_in_transit_cap=False, allow_pipeline=False)
        if actions[5] is None:
            actions[5] = _select_reorder_for_order(obs, order, strict_in_transit_cap=True, allow_pipeline=False)
        if actions[6] is None:
            actions[6] = _select_reorder_for_order(obs, order, strict_in_transit_cap=False, allow_pipeline=True)
        if actions[7] is None:
            actions[7] = _select_reorder_for_order(obs, order, strict_in_transit_cap=True, allow_pipeline=True, batch_all_pending=True)

    # 8: Safety buffer reorder for high-demand / stochastic resilience (widget_a or widget_b)
    if obs.pending_orders or len(obs.warehouses) > 1:
        target_wh = None
        if obs.warehouses:
            target_wh = min(obs.warehouses.keys(), key=lambda w: obs.warehouse_occupancies.get(w, 0.0))
        cap, occ, in_transit_vol = _get_hub_capacity_stats(obs, target_wh)
        safe_headroom = max(0.0, 0.75 * cap - (occ + in_transit_vol))
        if safe_headroom >= 6.0 and obs.balance >= 50.0:
            pid = "widget_a" if _get_hub_stock(obs, "widget_a", target_wh) + _get_hub_in_transit(obs, "widget_a", target_wh) < 4 else "widget_b"
            prod = WarehouseEnv.PRODUCTS[pid]
            qty = min(3 if pid == "widget_a" else 2, int(safe_headroom // prod.volume), int(obs.balance // prod.base_cost))
            if qty > 0 and (_get_hub_stock(obs, pid, target_wh) + _get_hub_in_transit(obs, pid, target_wh) < 5):
                actions[8] = Action(action_type=ActionType.REORDER_STOCK, product_id=pid, quantity=qty, warehouse_id=target_wh)

    mask = np.array([1.0 if a is not None else 0.0 for a in actions], dtype=np.float32)
    return actions, mask


# ---------------------------------------------------------------------------
# PyTorch Actor-Critic Network & PPO Agent
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """MLP Actor-Critic network with orthogonal initialization."""

    def __init__(self, obs_dim: int = FEATURE_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        logits = self.actor(h)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask <= 0.0, -1e8)
        value = self.critic(h).squeeze(-1)
        return logits, value


class PPOAgent:
    """Trainable & evaluatable PPO policy for WarehouseEnv."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = ActorCritic().to(self.device)

    def select_macro_action(
        self,
        obs: Observation,
        deterministic: bool = True,
    ) -> Tuple[int, Action, float, float, np.ndarray, np.ndarray]:
        """Select a macro-action and return (action_idx, concrete_Action, log_prob, value, features, mask)."""
        feats = extract_features(obs)
        actions, mask = resolve_macro_actions(obs)

        obs_t = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.model(obs_t, mask_t)
            dist = Categorical(logits=logits)
            if deterministic:
                act_idx = int(torch.argmax(logits, dim=-1).item())
            else:
                act_idx = int(dist.sample().item())
            log_prob = float(dist.log_prob(torch.tensor(act_idx, device=self.device)).item())
            val = float(value.item())

        chosen_action = actions[act_idx] or Action(action_type=ActionType.WAIT)
        return act_idx, chosen_action, log_prob, val, feats, mask

    def get_action(self, obs: Observation, deterministic: bool = True) -> Action:
        """Public inference interface matching BaselineAgent.get_action."""
        _, action, _, _, _, _ = self.select_macro_action(obs, deterministic=deterministic)
        return action

    def save(self, path: str = DEFAULT_CHECKPOINT_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model_state_dict": self.model.state_dict()}, path)

    def load(self, path: str = DEFAULT_CHECKPOINT_PATH) -> bool:
        if not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        return True


@dataclass
class RolloutBatch:
    obs: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


def _compute_gae(
    rewards: List[float],
    values: List[float],
    dones: List[bool],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[List[float], List[float]]:
    advantages = [0.0] * len(rewards)
    gae = 0.0
    next_val = 0.0
    for t in reversed(range(len(rewards))):
        non_terminal = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        advantages[t] = gae
        next_val = values[t]
    returns = [adv + val for adv, val in zip(advantages, values)]
    return returns, advantages


def train_ppo(
    episodes: int = 360,
    seed: int = 42,
    lr: float = 3e-4,
    save_path: str = DEFAULT_CHECKPOINT_PATH,
) -> Tuple[PPOAgent, List[float]]:
    """Train PPOAgent across all benchmark tasks and save the best checkpoint."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = PPOAgent()
    optimizer = torch.optim.Adam(agent.model.parameters(), lr=lr)
    tasks = create_tasks()

    all_obs: List[np.ndarray] = []
    all_masks: List[np.ndarray] = []
    all_acts: List[int] = []
    all_logprobs: List[float] = []
    all_returns: List[float] = []
    all_advs: List[float] = []

    episode_scores: List[float] = []
    best_eval_score = -1.0
    batch_episodes = 12

    for ep in range(1, episodes + 1):
        # Sample task uniformly with emphasis on harder multi-step tasks
        task = tasks[(ep - 1) % len(tasks)]
        ep_seed = seed + ep if task.initial_state.stochastic_mode else None
        env = WarehouseEnv(initial_state=task.initial_state, max_steps=task.max_steps, seed=ep_seed)
        obs = env.reset()

        ep_obs: List[np.ndarray] = []
        ep_masks: List[np.ndarray] = []
        ep_acts: List[int] = []
        ep_logprobs: List[float] = []
        ep_rewards: List[float] = []
        ep_values: List[float] = []
        ep_dones: List[bool] = []

        done = False
        while not done and env.episode_step < task.max_steps:
            act_idx, action, log_prob, val, feats, mask = agent.select_macro_action(obs, deterministic=False)
            next_obs, reward, done, info = env.step(action)

            # Scale reward for stable value estimation; add small bonus on clean fulfillment
            scaled_reward = reward / 100.0
            if done:
                final_grade = WarehouseGrader.grade(task, env.state())
                scaled_reward += final_grade * 2.0
                episode_scores.append(final_grade)

            ep_obs.append(feats)
            ep_masks.append(mask)
            ep_acts.append(act_idx)
            ep_logprobs.append(log_prob)
            ep_rewards.append(scaled_reward)
            ep_values.append(val)
            ep_dones.append(done)
            obs = next_obs

        rets, advs = _compute_gae(ep_rewards, ep_values, ep_dones)
        all_obs.extend(ep_obs)
        all_masks.extend(ep_masks)
        all_acts.extend(ep_acts)
        all_logprobs.extend(ep_logprobs)
        all_returns.extend(rets)
        all_advs.extend(advs)

        if ep % batch_episodes == 0 and len(all_obs) > 0:
            obs_t = torch.tensor(np.array(all_obs), dtype=torch.float32)
            masks_t = torch.tensor(np.array(all_masks), dtype=torch.float32)
            acts_t = torch.tensor(all_acts, dtype=torch.long)
            old_lp_t = torch.tensor(all_logprobs, dtype=torch.float32)
            rets_t = torch.tensor(all_returns, dtype=torch.float32)
            advs_t = torch.tensor(all_advs, dtype=torch.float32)
            advs_t = (advs_t - advs_t.mean()) / (advs_t.std() + 1e-8)

            agent.model.train()
            for _ in range(4):
                logits, values = agent.model(obs_t, masks_t)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(acts_t)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - old_lp_t)
                surr1 = ratio * advs_t
                surr2 = torch.clamp(ratio, 0.8, 1.2) * advs_t
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((values - rets_t) ** 2).mean()
                loss = policy_loss + 0.5 * value_loss - 0.02 * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.model.parameters(), 0.5)
                optimizer.step()

            all_obs.clear()
            all_masks.clear()
            all_acts.clear()
            all_logprobs.clear()
            all_returns.clear()
            all_advs.clear()

            # Periodically evaluate deterministic policy and keep best checkpoint
            eval_res = evaluate_ppo_local(agent=agent, seed=42)
            avg_score = sum(r["score"] for r in eval_res.values()) / len(eval_res)
            if avg_score >= best_eval_score:
                best_eval_score = avg_score
                agent.save(save_path)

    agent.load(save_path)
    return agent, episode_scores


def evaluate_ppo_local(
    agent: Optional[PPOAgent] = None,
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    seed: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate PPOAgent across all tasks locally without external APIs."""
    if agent is None:
        agent = PPOAgent()
        if not agent.load(checkpoint_path):
            agent, _ = train_ppo(episodes=240, save_path=checkpoint_path)

    agent.model.eval()
    tasks = create_tasks()
    results: Dict[str, Dict[str, float]] = {}

    for task in tasks:
        env = WarehouseEnv(initial_state=task.initial_state, max_steps=task.max_steps, seed=seed)
        obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done and steps < task.max_steps:
            action = agent.get_action(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1

        final_state = env.state()
        score = WarehouseGrader.grade(task, final_state)
        total_orders = max(len(task.initial_state.pending_orders), final_state.total_orders_seen)
        fill_rate = final_state.fulfilled_orders_count / total_orders if total_orders > 0 else 1.0

        results[task.id] = {
            "score": score,
            "total_reward": round(total_reward, 2),
            "total_profit": round(final_state.total_profit, 2),
            "fill_rate": round(fill_rate, 4),
            "over_capacity_penalties": round(final_state.over_capacity_penalties, 2),
            "steps": steps,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PPO agent on WarehouseEnv")
    parser.add_argument("--train", action="store_true", help="Train a fresh PPO policy.")
    parser.add_argument("--eval", action="store_true", help="Evaluate the PPO policy.")
    parser.add_argument("--episodes", type=int, default=360, help="Number of training episodes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH, help="Checkpoint file path.")
    args = parser.parse_args()

    if not args.train and not args.eval:
        args.eval = True

    agent: Optional[PPOAgent] = None
    if args.train:
        print(f"Training PPO agent for {args.episodes} episodes...")
        agent, _ = train_ppo(episodes=args.episodes, seed=args.seed, save_path=args.checkpoint)
        print(f"Saved best checkpoint to {args.checkpoint}")

    if args.eval:
        import json
        results = evaluate_ppo_local(agent=agent, checkpoint_path=args.checkpoint, seed=args.seed)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
