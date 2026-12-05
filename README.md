# 🏭 Warehouse Inventory Management OpenEnv

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&style=for-the-badge)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/charan300804/warehouse-inventory-openenv/actions/workflows/ci.yml/badge.svg)](https://github.com/charan300804/warehouse-inventory-openenv/actions/workflows/ci.yml)

A **production-grade OpenEnv environment** for training and evaluating RL and LLM agents in a realistic single- and multi-warehouse logistics simulation with volumetric capacity constraints, stochastic demand arrivals, and supplier disruptions.

---

## 🚀 Overview

This environment simulates a **Warehouse Management System (WMS)** where an agent acts as a logistics coordinator balancing:
- **Order Fulfillment**: Shipping products from the right warehouse hub before customer deadlines.
- **Supply Chain & Lead Times**: Reordering stock across varying lead times (`3`, `7`, `14` days) under supplier disruption delays.
- **Multi-Warehouse Rebalancing**: Transferring inventory across regional hubs (`transfer_stock`) to meet tight deadlines without overflowing local storage.
- **Volumetric Storage & Cash Flow**: Managing cubic capacity (`-$5.00/cu` over-capacity surcharge per step, `-$0.05/cu` holding cost per step) and liquid capital.
- **Stochastic Stress Episodes**: Handling dynamic incoming orders, supplier port congestion (`SUPPLIER_DISRUPTION`), demand spikes (`DEMAND_SPIKE`), and temporary capacity incidents (`WAREHOUSE_INCIDENT`).

---

## ⚙️ Environment Design

### Action Space
| Action | Parameters | Description |
|---|---|---|
| `fulfill_order` | `order_id`, optional `warehouse_id` | Ships an order from stock. Generates revenue (`price_per_unit × quantity`). |
| `reorder_stock` | `product_id`, `quantity`, optional `warehouse_id` | Purchases stock (`base_cost × quantity`). Arrives after product lead time + any active disruption delay. |
| `transfer_stock` | `product_id`, `quantity`, `warehouse_id`, `target_warehouse_id` | Transfers stock between regional hubs in multi-warehouse tasks (`$1.00 + $0.25 × qty` fee). |
| `wait` | — | Advances simulation by 1 day: processes deliveries, stochastic arrivals/events, and expires overdue orders. |

### Observation Space
| Field | Type | Description |
|---|---|---|
| `day` | `int` | Current simulation day |
| `inventory` | `dict[str, int]` | Aggregate stock levels per product (units) |
| `warehouses` | `dict[str, dict[str, int]]` | Per-warehouse stock levels (multi-hub tasks) |
| `warehouse_capacities` | `dict[str, float]` | Per-warehouse volumetric limits (cu) |
| `warehouse_occupancies` | `dict[str, float]` | Per-warehouse current cubic usage (cu) |
| `pending_orders` | `list[Order]` | Customer orders with deadlines, prices, and optional target hub |
| `upcoming_deliveries` | `list[Delivery]` | In-transit reorders with arrival days and destination hub |
| `active_events` | `list[Event]` | Active demand spikes, supplier disruptions, and capacity incidents |
| `balance` | `float` | Current liquid capital ($) |
| `warehouse_capacity` | `float` | Total cubic capacity |
| `current_occupancy` | `float` | Total cubic units currently stored |
| `total_profit` | `float` | Net profit (`total_revenue - total_cost`) |
| `over_capacity_penalties` | `float` | Cumulative over-capacity surcharges incurred ($) |

### Reward Function
| Event | Reward |
|---|---|
| Successful order fulfillment | `+price_per_unit × quantity` |
| Expired order (deadline missed) | `−$20.00` per order |
| Storage holding cost | `−$0.05` per cubic unit per step |
| Over-capacity surcharge | `−$5.00` per cubic unit over hub limit per step |
| Invalid action | `−$10.00` flat |
| Reorder placed | `−$1.00` bookkeeping signal |
| Inter-warehouse transfer | `−($1.00 + $0.25 × quantity)` |

### Product Catalog
| Product | Cost | Sale Price | Volume | Lead Time |
|---|---|---|---|---|
| `widget_a` | $10 | $20 | 2 cu | 3 days |
| `widget_b` | $50 | $100 | 5 cu | 7 days |
| `widget_c` | $200 | $450 | 15 cu | 14 days |

---

## 📊 Tasks

| Task | Difficulty | Objective | Target Profit | Max Steps |
|---|---|---|---|---|
| **task_1** | 🟢 Easy | Fulfill 3 simple orders with starting stock | $200 | 20 |
| **task_2** | 🟡 Medium | Low initial stock — reorder and manage lead times | $800 | 40 |
| **task_3** | 🔴 Hard | Zero stock, luxury Widget C items, tiny 30 cu warehouse | $2,500 | 60 |
| **task_4** | ⚫ Expert | High volume + volumetric limits + demand spike on day 5 | $5,000 | 80 |
| **task_5** | 🔴 Hard | Multi-hub (`west`/`east`) distribution with tight 60 cu hub caps & transfers | $1,200 | 45 |
| **task_6** | ⚫ Expert | Multi-hub stochastic demand arrivals, supplier disruptions & incidents | $2,500 | 60 |

---

## 🏆 Benchmark: Heuristic Baseline vs. PPO RL Policy

Evaluated locally via `python evaluate_agents.py` (deterministic tasks evaluated at `seed=42`; stochastic `task_6` averaged across 5 seeds `42..46`) without external API keys:

| Task | Difficulty | Policy | Total Reward | Net Profit ($) | Fill Rate | Over-Cap Penalty ($) | Grader Score |
|---|---|---|---|---|---|---|---|
| `task_1` | Easy | Heuristic Baseline | 220.65 | 220.65 | 100.00% | 0.00 | 1.0000 |
| `task_1` | Easy | **PPO RL Policy** | 220.80 | 220.80 | 100.00% | 0.00 | **1.0000** |
| `task_2` | Medium | Heuristic Baseline | 884.25 | 557.25 | 100.00% | 0.00 | 0.7876 |
| `task_2` | Medium | **PPO RL Policy** | 884.25 | 557.25 | 100.00% | 0.00 | **0.7876** |
| `task_3` | Hard | Heuristic Baseline | 2,135.00 | 1,337.00 | 40.00% | 0.00 | 0.4944 |
| `task_3` | Hard | **PPO RL Policy** | 4,578.50 | 2,583.50 | 100.00% | 900.00 | **1.0000** |
| `task_4` | Expert | Heuristic Baseline | 3,536.50 | 2,042.50 | 60.00% | 0.00 | 0.4659 |
| `task_4` | Expert | **PPO RL Policy** | 6,334.25 | 3,836.25 | 100.00% | 0.00 | **0.8371** |
| `task_5` | Hard | Heuristic Baseline | 1,037.10 | 452.10 | 80.00% | 0.00 | 0.5037 |
| `task_5` | Hard | **PPO RL Policy** | 1,592.20 | 1,156.20 | 100.00% | 0.00 | **0.9744** |
| `task_6` | Expert | Heuristic Baseline | 3,048.04 | 1,939.84 | 76.93% | 0.00 | 0.7642 |
| `task_6` | Expert | **PPO RL Policy** | 3,152.48 | 1,939.28 | 75.67% | 0.00 | **0.7700** |
| **MEAN** | **All** | **Heuristic Baseline** | **1,810.26** | **1,091.56** | **76.16%** | **0.00** | **0.6693** |
| **MEAN** | **All** | **PPO RL Policy** | **2,793.75** | **1,715.55** | **95.94%** | **150.00** | **0.8948** |

> **Key Takeaway:** The trained PyTorch PPO policy improves mean Grader Score from **0.6693 → 0.8948** (+33.7%), increases mean fill rate from **76.16% → 95.94%**, and raises mean net profit by **+57.2%**, learning pipelined lead-time reordering on `task_3`/`task_4` and cross-hub stock transfers on `task_5`.

---

## 🛠️ Setup & Usage

### 1. Local Installation
```bash
git clone https://github.com/charan300804/warehouse-inventory-openenv.git
cd warehouse-inventory-openenv
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
pip install pytest ruff
ruff check .
pytest -v
```

### 3. Train & Evaluate RL Policy vs. Baseline (No API Keys Needed)
```bash
# Train PPO policy (saves checkpoints/ppo_warehouse.pt) and evaluate
python rl_agent.py --train --episodes 360 --eval

# Run local heuristic baseline
python baseline.py --mode heuristic

# Run side-by-side benchmark table (Heuristic vs. PPO)
python evaluate_agents.py
```

### 4. Launch Visual Replay & Analytics Dashboard
```bash
streamlit run dashboard.py
```
Inspect daily decisions step-by-step, cash flow & net profit curves, volumetric capacity utilization, active stochastic events, and side-by-side policy comparisons.

### 5. Run the FastAPI OpenEnv Server
```bash
python main.py
# → Swagger UI available at: http://localhost:8000/docs
```

### 6. Running the Optional GPT-4o LLM Baseline
```bash
export OPENAI_API_KEY='sk-your-key-here'
python main.py &
python baseline.py --mode llm
```

### 7. Running with Docker
```bash
docker build -t warehouse-env .
docker run -p 8000:8000 warehouse-env
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check and welcome message |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/tasks` | List all 6 tasks + action/observation JSON schemas |
| `POST` | `/reset?task_id=<id>&seed=<seed>` | Reset environment for a specific task (optional seed) |
| `POST` | `/step` | Submit one agent action (`fulfill_order`, `reorder_stock`, `transfer_stock`, `wait`) |
| `GET` | `/state` | Full internal state (with history log & step snapshots) |
| `GET` | `/grader` | Score the current episode (`0.0–1.0`) |
| `POST` | `/baseline` | Trigger `baseline.py` (requires `OPENAI_API_KEY`) |

---

## 🗂️ Project Structure

```
warehouse-inventory-openenv/
├── main.py                      # FastAPI server — REST endpoints
├── environment.py               # Core simulation engine (WarehouseEnv)
├── models.py                    # Pydantic v2 data models
├── tasks.py                     # 6 benchmark tasks + WarehouseGrader
├── baseline.py                  # HeuristicBaselineAgent + GPT-4o BaselineAgent
├── rl_agent.py                  # PyTorch PPO actor-critic agent (--train / --eval)
├── evaluate_agents.py           # Side-by-side benchmark script
├── dashboard.py                 # Streamlit visual replay & analytics dashboard
├── checkpoints/ppo_warehouse.pt # Pre-trained PPO checkpoint
├── tests/                       # Comprehensive pytest suite
├── .github/workflows/ci.yml     # GitHub Actions CI (ruff + pytest)
├── pyproject.toml               # Pytest & Ruff configuration
├── openenv.yaml                 # OpenEnv specification
├── requirements.txt             # Python dependencies
└── Dockerfile                   # Docker container config
```

---

## 📜 License

MIT License — feel free to use, modify, and build upon this environment.
