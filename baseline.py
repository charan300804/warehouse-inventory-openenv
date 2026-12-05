"""
Baseline Agents for the Warehouse Inventory Management OpenEnv.

Provides:
1. HeuristicBaselineAgent: A deterministic, API-key-free rule-based logistics baseline
   supporting both single-warehouse and multi-warehouse observations.
2. BaselineAgent: The original GPT-4o LLM-powered agent (requires OPENAI_API_KEY).

Usage:
    # Local heuristic baseline (no API key required):
    python baseline.py --mode heuristic

    # GPT-4o LLM baseline against running OpenEnv server:
    export OPENAI_API_KEY='sk-...'
    python baseline.py --mode llm
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Optional

import requests

from environment import WarehouseEnv
from models import Action, ActionType, Observation
from tasks import WarehouseGrader, create_tasks

BASE_URL: str = os.getenv("ENV_URL", "http://localhost:8000")
OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
REQUEST_TIMEOUT: int = 30


# ---------------------------------------------------------------------------
# Heuristic Baseline Agent (No external API keys required)
# ---------------------------------------------------------------------------

class HeuristicBaselineAgent:
    """
    Myopic rule-based baseline agent (no external API keys required).

    Decision rules:
    1. Fulfill the first feasible pending order (earliest deadline first).
    2. For the earliest-deadline unfulfillable order, if (stock + in_transit < needed),
       reorder the full order quantity (if affordable).
    3. Otherwise wait.
    """

    def get_action(self, observation: Observation) -> Action:
        if not observation.pending_orders:
            return Action(action_type=ActionType.WAIT)

        # 1. Try to fulfill any feasible order (ordered by deadline)
        sorted_orders = sorted(observation.pending_orders, key=lambda o: (o.deadline, o.id))
        for order in sorted_orders:
            if observation.warehouses:
                if order.warehouse_id:
                    avail = observation.warehouses.get(order.warehouse_id, {}).get(order.product_id, 0)
                    if avail >= order.quantity:
                        return Action(
                            action_type=ActionType.FULFILL_ORDER,
                            order_id=order.id,
                            warehouse_id=order.warehouse_id,
                        )
                else:
                    for wh, inv in observation.warehouses.items():
                        if inv.get(order.product_id, 0) >= order.quantity:
                            return Action(
                                action_type=ActionType.FULFILL_ORDER,
                                order_id=order.id,
                                warehouse_id=wh,
                            )
            else:
                if observation.inventory.get(order.product_id, 0) >= order.quantity:
                    return Action(action_type=ActionType.FULFILL_ORDER, order_id=order.id)

        # 2. Reorder for the earliest-deadline unfulfillable order if not already in transit
        for order in sorted_orders:
            wh = order.warehouse_id
            if observation.warehouses and not wh:
                wh = next(iter(observation.warehouses))

            if observation.warehouses and wh:
                on_hand = observation.warehouses.get(wh, {}).get(order.product_id, 0)
                in_transit = sum(
                    d.quantity
                    for d in observation.upcoming_deliveries
                    if d.product_id == order.product_id and d.warehouse_id == wh
                )
            else:
                on_hand = observation.inventory.get(order.product_id, 0)
                in_transit = sum(
                    d.quantity
                    for d in observation.upcoming_deliveries
                    if d.product_id == order.product_id
                )

            deficit = order.quantity - (on_hand + in_transit)
            if deficit > 0:
                unit_cost = WarehouseEnv.PRODUCTS[order.product_id].base_cost
                # Myopic order-up-to-order quantity
                if observation.balance >= unit_cost * deficit:
                    return Action(
                        action_type=ActionType.REORDER_STOCK,
                        product_id=order.product_id,
                        quantity=deficit,
                        warehouse_id=wh,
                    )

        return Action(action_type=ActionType.WAIT)


# ---------------------------------------------------------------------------
# LLM Baseline Agent (GPT-4o)
# ---------------------------------------------------------------------------

class BaselineAgent:
    """
    An LLM-powered agent that queries GPT-4o for each action decision.

    The agent is given the full observation (day, inventory, balance, orders,
    deliveries, events) and must return an action in JSON format.
    """

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def get_action(self, observation: Observation) -> Action:
        """
        Query GPT-4o with the current observation and return a parsed Action.
        """
        prompt = f"""You are a warehouse inventory manager agent. Your goal is to maximize profit.

=== CURRENT STATE ===
Day: {observation.day}
Balance: ${observation.balance:.2f}
Warehouse Capacity: {observation.warehouse_capacity} cubic units
Current Occupancy: {observation.current_occupancy:.1f} cubic units
Inventory: {json.dumps(observation.inventory, indent=2)}
Warehouses: {json.dumps(observation.warehouses, indent=2)}

Pending Orders (fulfill these to earn revenue):
{json.dumps([o.model_dump() for o in observation.pending_orders], indent=2)}

Upcoming Deliveries (stock in transit):
{json.dumps([d.model_dump() for d in observation.upcoming_deliveries], indent=2)}

Active Events:
{json.dumps([e.model_dump() for e in observation.active_events], indent=2)}

Last Message: {observation.message}

=== PRODUCT CATALOG ===
- widget_a: cost=$10, sale_price=$20, volume=2 cu, lead_time=3 days
- widget_b: cost=$50, sale_price=$100, volume=5 cu, lead_time=7 days
- widget_c: cost=$200, sale_price=$450, volume=15 cu, lead_time=14 days

=== PENALTY RULES ===
- Expired order: -$20 per order
- Storage cost: -$0.05 per cubic unit per step
- Over-capacity: -$5.00 per cubic unit over limit per step
- Invalid action: -$10

=== INSTRUCTIONS ===
Choose exactly ONE action. Respond ONLY with a JSON object matching one of:
  {{"action_type": "fulfill_order", "order_id": "<id>"}}
  {{"action_type": "reorder_stock", "product_id": "<widget_a|widget_b|widget_c>", "quantity": <positive_int>, "warehouse_id": "<optional>"}}
  {{"action_type": "transfer_stock", "product_id": "<widget_a|widget_b|widget_c>", "quantity": <positive_int>, "warehouse_id": "<src>", "target_warehouse_id": "<dst>"}}
  {{"action_type": "wait"}}
"""

        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a logistics expert agent. Always respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }

        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=self.headers,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        content = response.json()["choices"][0]["message"]["content"]

        try:
            action_data = json.loads(content)
            action_data = {k: v for k, v in action_data.items() if v is not None}
            return Action(**action_data)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            print(f"  [WARN] Could not parse action from LLM response: {content!r}. Error: {e}")
            return Action(action_type=ActionType.WAIT)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_heuristic_local(seed: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """Run HeuristicBaselineAgent locally across all tasks without external APIs."""
    agent = HeuristicBaselineAgent()
    tasks = create_tasks()
    results: Dict[str, Dict[str, float]] = {}

    for task in tasks:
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

        results[task.id] = {
            "score": score,
            "total_reward": round(total_reward, 2),
            "total_profit": round(final_state.total_profit, 2),
            "fill_rate": round(fill_rate, 4),
            "over_capacity_penalties": round(final_state.over_capacity_penalties, 2),
            "steps": steps,
        }

    return results


def _server_get(path: str) -> dict:
    """GET request to the OpenEnv server with error handling."""
    try:
        r = requests.get(f"{BASE_URL}{path}", timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        print(f"[ERROR] Cannot connect to OpenEnv server at {BASE_URL}.")
        print("        Start it with: python main.py")
        sys.exit(1)


def _server_post(path: str, **kwargs) -> dict:
    """POST request to the OpenEnv server with error handling."""
    try:
        r = requests.post(f"{BASE_URL}{path}", timeout=REQUEST_TIMEOUT, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        print(f"[ERROR] Cannot connect to OpenEnv server at {BASE_URL}.")
        print("        Start it with: python main.py")
        sys.exit(1)
    except requests.HTTPError as e:
        print(f"[ERROR] Server returned {e.response.status_code}: {e.response.text[:300]}")
        sys.exit(1)


def run_llm_evaluation() -> Dict[str, float]:
    """Run the GPT-4o baseline agent against a running OpenEnv server."""
    if not OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY is not set.")
        print("        Use --mode heuristic for local offline evaluation, or export OPENAI_API_KEY.")
        sys.exit(1)

    agent = BaselineAgent(OPENAI_API_KEY)
    tasks_data = _server_get("/tasks")
    task_ids = [t["id"] for t in tasks_data["tasks"]]
    results: Dict[str, float] = {}

    for task_id in task_ids:
        obs_data = _server_post(f"/reset?task_id={task_id}")
        obs = Observation(**obs_data)
        done = False
        steps = 0

        while not done and steps < 100:
            try:
                action = agent.get_action(obs)
            except Exception:
                action = Action(action_type=ActionType.WAIT)

            step_resp = _server_post("/step", json=action.model_dump(mode="json"))
            obs = Observation(**step_resp["observation"])
            done = step_resp["done"]
            steps += 1
            time.sleep(0.1)

        score_resp = _server_get("/grader")
        results[task_id] = score_resp["score"]
        print(f"  {task_id}: score={score_resp['score']:.4f}, profit=${score_resp.get('total_profit', 0):.2f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Warehouse OpenEnv Baseline Agent")
    parser.add_argument(
        "--mode",
        choices=["heuristic", "llm"],
        default="heuristic" if not OPENAI_API_KEY else "llm",
        help="Evaluation mode: local heuristic (no API key) or GPT-4o LLM.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for stochastic tasks.")
    args = parser.parse_args()

    if args.mode == "heuristic":
        results = evaluate_heuristic_local(seed=args.seed)
        print(json.dumps(results, indent=2))
    else:
        run_llm_evaluation()


if __name__ == "__main__":
    main()
