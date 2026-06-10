# 🏭 Warehouse Inventory Management OpenEnv

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic)](https://docs.pydantic.dev/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)](https://www.docker.com/)
[![GitHub](https://img.shields.io/badge/GitHub-charan300804%2Fwarehouse--inventory--openenv-181717?logo=github)](https://github.com/charan300804/warehouse-inventory-openenv)

A **production-grade OpenEnv environment** for training and evaluating AI agents in a real-world logistics simulation.

---

## 🚀 Overview

This environment simulates a **Warehouse Management System (WMS)** where an agent acts as a logistics coordinator. The agent must balance:
- **Order Fulfillment**: Shipping products to customers before deadlines.
- **Supply Chain Management**: Reordering stock with varying lead times.
- **Financial Optimization**: Managing cash flow and storage costs.
- **Warehouse Constraints**: Operating within volumetric storage capacity limits.

---

## ⚙️ Environment Design

### Action Space
The agent can perform the following actions:
- `fulfill_order(order_id)` — Ships an item. Generates revenue but consumes inventory.
- `reorder_stock(product_id, quantity)` — Purchases stock. Costs money and takes days to arrive.
- `wait()` — Advances the simulation by 1 day. Deliveries arrive, orders may expire, and storage costs are applied.

### Observation Space
The observation includes:
| Field | Type | Description |
|---|---|---|
| `day` | int | Current simulation day |
| `inventory` | dict | Stock levels per product (units) |
| `pending_orders` | list | Customer orders with deadlines and quantities |
| `upcoming_deliveries` | list | Orders currently in transit |
| `active_events` | list | Currently active stochastic events |
| `balance` | float | Current liquid capital ($) |
| `warehouse_capacity` | float | Max cubic units the warehouse can hold |
| `current_occupancy` | float | Current total cubic units in use |

### Reward Function
The environment provides a **dense reward signal**:
| Event | Reward |
|---|---|
| Successful order fulfillment | +`price_per_unit × quantity` |
| Expired order (deadline missed) | −$20 per order |
| Storage holding cost | −$0.05 per cubic unit per step |
| Over-capacity surcharge | −$5.00 per cubic unit over limit per step |
| Invalid action | −$10 flat |
| Reorder placed | −$1 (bookkeeping signal) |

### Volumetric & Weight Constraints
- **Product Volume**: Items occupy real cubic space (Widget C is 7.5× larger than Widget A).
- **Warehouse Capacity**: Measured in cubic units — agents must optimize for space, not just unit count.

### Product Catalog
| Product | Cost | Sale Price | Volume | Lead Time |
|---|---|---|---|---|
| Widget A | $10 | $20 | 2 cu | 3 days |
| Widget B | $50 | $100 | 5 cu | 7 days |
| Widget C | $200 | $450 | 15 cu | 14 days |

### Dynamic Events
The environment features **stochastic events** that fire at specific simulation days:
- **Demand Spike** (day 5): Multiplier on product prices and order urgency.
- **Logistics Delays**: Impacting reorder lead times.
- **Warehouse Incidents**: Temporary reduction in effective capacity.

---

## 📊 Tasks

| Task | Difficulty | Objective | Target Profit | Max Steps |
|---|---|---|---|---|
| **task_1** | 🟢 Easy | Fulfill 3 simple orders with starting stock | $200 | 20 |
| **task_2** | 🟡 Medium | Low initial stock — reorder and manage lead times | $800 | 40 |
| **task_3** | 🔴 Hard | Zero stock, luxury Widget C items, tiny 30 cu warehouse | $2,500 | 60 |
| **task_4** | ⚫ Expert | High volume + volumetric limits + demand spike on day 5 | $5,000 | 80 |

---

## 🛠️ Setup & Usage

### Local Development
```bash
# Clone the repo
git clone https://github.com/charan300804/warehouse-inventory-openenv.git
cd warehouse-inventory-openenv

# Install dependencies
pip install -r requirements.txt

# Start the server
python main.py
# → Swagger UI available at: http://localhost:8000/docs
```

### Running with Docker
```bash
docker build -t warehouse-env .
docker run -p 8000:8000 warehouse-env
```

### Running the Baseline Agent (GPT-4o)
```bash
# Set your OpenAI API Key
export OPENAI_API_KEY='sk-your-key-here'

# Make sure the server is running first
python main.py &

# Run the baseline evaluation
python baseline.py
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check and welcome message |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/tasks` | List all tasks + action/observation JSON schemas |
| `POST` | `/reset?task_id=<id>` | Reset environment for a specific task |
| `POST` | `/step` | Submit one agent action |
| `GET` | `/state` | Full internal state (with history log) |
| `GET` | `/grader` | Score the current episode (0.0–1.0) |
| `POST` | `/baseline` | Run the GPT-4o baseline agent (requires `OPENAI_API_KEY`) |

### Example: Full Agent Loop
```python
import requests

BASE = "http://localhost:8000"

# 1. Reset for task_1
obs = requests.post(f"{BASE}/reset?task_id=task_1").json()

# 2. Agent loop
done = False
while not done:
    # Your agent decides an action:
    action = {"action_type": "fulfill_order", "order_id": obs["pending_orders"][0]["id"]}
    # or: {"action_type": "reorder_stock", "product_id": "widget_a", "quantity": 10}
    # or: {"action_type": "wait"}

    resp = requests.post(f"{BASE}/step", json=action).json()
    obs = resp["observation"]
    done = resp["done"]
    print(f"Day {obs['day']} | Reward: {resp['reward']} | Balance: ${obs['balance']:.2f}")

# 3. Get final score
result = requests.get(f"{BASE}/grader").json()
print(f"Final Score: {result['score']:.4f}")
```

---

## 🧠 Evaluation

The environment includes a programmatic grader that evaluates performance based on:
- **Profitability** (70%): `total_profit / target_profit` (clamped to 1.0)
- **Fulfillment Rate** (30%): `orders_fulfilled / total_orders`

**Score range: 0.0 to 1.0**

---

## 🗂️ Project Structure

```
warehouse-inventory-openenv/
├── main.py           # FastAPI server — all REST endpoints
├── environment.py    # Core simulation engine (WarehouseEnv)
├── models.py         # Pydantic v2 data models
├── tasks.py          # Task definitions + WarehouseGrader
├── baseline.py       # GPT-4o baseline agent
├── openenv.yaml      # OpenEnv spec (schema, task list)
├── requirements.txt  # Python dependencies
└── Dockerfile        # Docker container config
```

---

## 📦 Dependencies

```
fastapi
uvicorn[standard]
pydantic>=2.0
pydantic-settings
requests
httpx
openai
```

---

## 🤖 Building Your Own Agent

Implement the loop:
1. Call `POST /reset?task_id=<id>` → get initial `Observation`
2. Observe the state (`inventory`, `balance`, `pending_orders`, `upcoming_deliveries`, `active_events`)
3. Choose an action and call `POST /step`
4. Repeat until `done == true`
5. Call `GET /grader` for your final score

Your agent can be rule-based, RL-trained, or LLM-powered — the REST interface is agent-agnostic.

---

## 📜 License

MIT License — feel free to use, modify, and build upon this environment.
