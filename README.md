# Warehouse Inventory Management OpenEnv

A production-grade OpenEnv environment for training and evaluating AI agents in a real-world logistics simulation.

## 🚀 Overview

This environment simulates a **Warehouse Management System (WMS)** where an agent acts as a logistics coordinator. The agent must balance:
- **Order Fulfillment**: Shipping products to customers before deadlines.
- **Supply Chain Management**: Reordering stock with varying lead times.
- **Financial Optimization**: Managing cash flow and storage costs.
- **Warehouse Constraints**: Operating within storage capacity limits.

## ⚙️ Environment Design

### Action Space
The agent can perform the following actions:
- `fulfill_order(order_id)`: Ships an item. Generates revenue but consumes inventory.
- `reorder_stock(product_id, quantity)`: Purchases stock. Costs money and takes days to arrive.
- `wait()`: Advances the simulation by 1 day. Deliveries arrive, orders may expire, and storage costs are applied.

### Observation Space
The observation includes:
- `inventory`: Current stock levels for all products.
- `pending_orders`: List of customer orders with deadlines and quantities.
- `upcoming_deliveries`: Orders currently in transit.
- `balance`: Current liquid capital.
- `warehouse_capacity`: Max units the warehouse can hold.
- `current_occupancy`: Current total units in stock.

### Reward Function
The environment provides a **dense reward signal**:
- **Positive Reward**: Successful fulfillment (based on order value).
- **Negative Reward**: 
  - Expired orders (deadlines missed).
  - Storage costs ($0.5/unit/day).
  - Over-capacity penalties ($5.0/unit/day).
  - Invalid actions (e.g., fulfilling without stock).

### Volumetric & Weight Constraints
- **Product Volume**: Items now occupy real space (e.g., Widget C is 15x larger than Widget A).
- **Warehouse Capacity**: Measured in cubic units, requiring agents to optimize for space, not just unit count.

### Dynamic Events
The environment now features **stochastic events**:
- **Demand Spikes**: Multiplier on product prices and order urgency.
- **Logistics Delays**: Impacting reorder lead times.
- **Warehouse Incidents**: Temporary reduction in effective capacity.

## 📊 Tasks

| Task | Difficulty | Objective |
| --- | --- | --- |
| **Task 1** | Easy | Fulfill 3 simple orders with starting stock. |
| **Task 2** | Medium | Low initial stock. Must reorder and manage lead times. |
| **Task 3** | Hard | Zero stock, high-value luxury items, small warehouse. |
| **Task 4** | Expert | **Black Swan**: High volume, tight space, and dynamic events. |

## 🛠️ Setup & Usage

### Running with Docker
```bash
docker build -t warehouse-env .
docker run -p 8000:8000 warehouse-env
```

### Local Development
```bash
pip install -r requirements.txt
python main.py
```

### Running Baseline Agent
1. Set your OpenAI API Key:
   ```bash
   export OPENAI_API_KEY='your-key-here'
   ```
2. Run the script:
   ```bash
   python baseline.py
   ```

## 🧠 Evaluation
The environment includes a programmatic grader that evaluates performance based on:
- **Profitability**: Total revenue minus all costs.
- **Fulfillment Rate**: Percentage of orders successfully shipped.

Scores range from **0.0 to 1.0**.
