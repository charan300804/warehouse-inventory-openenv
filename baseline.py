"""
Baseline Agent for the Warehouse Inventory Management OpenEnv.

This agent uses GPT-4o to decide actions at each step of the simulation.
It calls the local OpenEnv server (http://localhost:8000 by default) and the
OpenAI Chat Completions API.

Usage:
    export OPENAI_API_KEY='sk-...'
    python baseline.py

Environment variables:
    OPENAI_API_KEY  Required. Your OpenAI API key.
    ENV_URL         Optional. The base URL of the OpenEnv server (default: http://localhost:8000).
"""

import os
import json
import sys
import time
import requests
from typing import Optional
from models import Observation, Action, ActionType


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_URL: str = os.getenv("ENV_URL", "http://localhost:8000")
OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
REQUEST_TIMEOUT: int = 30  # seconds


# ---------------------------------------------------------------------------
# Baseline Agent
# ---------------------------------------------------------------------------

class BaselineAgent:
    """
    An LLM-powered agent that queries GPT-4o for each action decision.

    The agent is given the full observation (day, inventory, balance, orders,
    deliveries, events) and must return one of three actions in JSON format.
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

        Raises:
            requests.HTTPError: If the OpenAI API returns a non-2xx status.
            ValueError: If the API response cannot be parsed as a valid Action.
        """
        prompt = f"""You are a warehouse inventory manager agent. Your goal is to maximize profit.

=== CURRENT STATE ===
Day: {observation.day}
Balance: ${observation.balance:.2f}
Warehouse Capacity: {observation.warehouse_capacity} cubic units
Current Occupancy: {observation.current_occupancy:.1f} cubic units
Inventory: {json.dumps(observation.inventory, indent=2)}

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
  {{"action_type": "reorder_stock", "product_id": "<widget_a|widget_b|widget_c>", "quantity": <positive_int>}}
  {{"action_type": "wait"}}

Strategy tips:
- Fulfill orders you have stock for ASAP (esp. those with tight deadlines).
- Reorder early enough to account for lead times.
- WAIT when waiting for deliveries or no good action is available.
- Don't reorder more than you can store (check capacity vs occupancy).
"""

        payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "You are a logistics expert agent. Always respond with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,  # Low temp for consistent decision-making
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
            # Remove None/null fields before parsing to avoid validation noise
            action_data = {k: v for k, v in action_data.items() if v is not None}
            return Action(**action_data)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            print(f"  [WARN] Could not parse action from LLM response: {content!r}. Error: {e}")
            print("  [WARN] Defaulting to WAIT action.")
            return Action(action_type=ActionType.WAIT)


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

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


def run_evaluation():
    """Run the baseline agent against all available tasks and print a score summary."""
    if not OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY is not set.")
        print("        Run: export OPENAI_API_KEY='your-key-here'")
        sys.exit(1)

    agent = BaselineAgent(OPENAI_API_KEY)

    # Fetch available tasks
    tasks_data = _server_get("/tasks")
    task_ids = [t["id"] for t in tasks_data["tasks"]]
    print(f"Found {len(task_ids)} tasks: {task_ids}\n")

    results = {}

    for task_id in task_ids:
        print(f"{'=' * 60}")
        print(f"  Task: {task_id}")
        print(f"{'=' * 60}")

        # Reset the environment
        obs_data = _server_post(f"/reset?task_id={task_id}")
        obs = Observation(**obs_data)

        done = False
        steps = 0
        max_steps = 100  # Safety cap

        while not done and steps < max_steps:
            print(f"  Step {steps:>3} | Day {obs.day:>3} | Balance ${obs.balance:>10.2f} | "
                  f"Pending orders: {len(obs.pending_orders)} | "
                  f"Deliveries: {len(obs.upcoming_deliveries)}")

            # Get action from LLM agent
            try:
                action = agent.get_action(obs)
            except requests.HTTPError as e:
                print(f"  [ERROR] OpenAI API call failed: {e}. Defaulting to WAIT.")
                action = Action(action_type=ActionType.WAIT)
            except Exception as e:
                print(f"  [ERROR] Unexpected error during action selection: {e}. Defaulting to WAIT.")
                action = Action(action_type=ActionType.WAIT)

            print(f"         → Action: {action.action_type.value}"
                  + (f" | order_id={action.order_id}" if action.order_id else "")
                  + (f" | product_id={action.product_id}, qty={action.quantity}" if action.product_id else ""))

            # Send action to environment
            step_resp = _server_post("/step", json=action.model_dump(mode="json"))
            obs = Observation(**step_resp["observation"])
            done = step_resp["done"]
            steps += 1

            # Small delay to avoid hammering APIs
            time.sleep(0.1)

        # Fetch final score
        score_resp = _server_get("/grader")
        score = score_resp["score"]
        print(f"\n  ✅ Task {task_id} finished in {steps} steps.")
        print(f"     Score:          {score:.4f}")
        print(f"     Total Profit:   ${score_resp.get('total_profit', 0):.2f}")
        print(f"     Target Profit:  ${score_resp.get('target_profit', 0):.2f}")
        fd = score_resp.get("fulfillment_details", {})
        print(f"     Fulfilled:      {fd.get('fulfilled_orders', '?')}/{fd.get('total_orders', '?')} orders\n")

        results[task_id] = score

    # Summary
    print(f"\n{'=' * 60}")
    print("  FINAL RESULTS")
    print(f"{'=' * 60}")
    for task_id, score in results.items():
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"  {task_id}: [{bar}] {score:.4f}")
    avg = sum(results.values()) / len(results) if results else 0
    print(f"\n  Average Score: {avg:.4f}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_evaluation()
