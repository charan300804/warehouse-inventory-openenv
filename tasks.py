from typing import List

from models import Order, State, Task


def create_tasks() -> List[Task]:
    """
    Create all benchmark tasks with pre-defined initial states.

    Task Difficulty Ladder:
        task_1 (Easy)   - Stock already available, just fulfill.
        task_2 (Medium) - Low stock, must reorder and track lead times.
        task_3 (Hard)   - Zero stock, luxury items, tight warehouse.
        task_4 (Expert) - High volume + volumetric limits + dynamic events.
        task_5 (Hard)   - Multi-warehouse distribution with regional capacities & transfers.
        task_6 (Expert) - Stochastic demand arrivals + supplier disruptions + incidents.
    """
    tasks = []

    # ------------------------------------------------------------------
    # Task 1: Easy — Basic Fulfillment
    # ------------------------------------------------------------------
    t1_state = State(
        inventory={"widget_a": 10, "widget_b": 5},
        pending_orders=[
            Order(id="order_1", product_id="widget_a", quantity=2, price_per_unit=25.0, deadline=5),
            Order(id="order_2", product_id="widget_b", quantity=1, price_per_unit=110.0, deadline=10),
            Order(id="order_3", product_id="widget_a", quantity=3, price_per_unit=22.0, deadline=15),
        ],
        balance=500.0,
        warehouse_capacity=100,
    )
    tasks.append(Task(
        id="task_1",
        name="Basic Fulfillment",
        description=(
            "Stock is already available. Fulfill all 3 customer orders before their deadlines. "
            "No reordering required. Optimize for speed to minimize holding costs."
        ),
        difficulty="Easy",
        max_steps=20,
        initial_state=t1_state,
        target_profit=200.0,
    ))

    # ------------------------------------------------------------------
    # Task 2: Medium — Supply Chain Management
    # ------------------------------------------------------------------
    t2_state = State(
        inventory={"widget_a": 2},
        pending_orders=[
            Order(id="o2_1", product_id="widget_a", quantity=5, price_per_unit=30.0, deadline=10),
            Order(id="o2_2", product_id="widget_b", quantity=2, price_per_unit=120.0, deadline=15),
            Order(id="o2_3", product_id="widget_c", quantity=1, price_per_unit=500.0, deadline=25),
        ],
        balance=1000.0,
        warehouse_capacity=50,
    )
    tasks.append(Task(
        id="task_2",
        name="Supply Chain Startup",
        description=(
            "Low initial stock. Must reorder items and manage lead times "
            "(Widget A: 3 days, Widget B: 7 days, Widget C: 14 days) "
            "to fulfill high-value orders on time."
        ),
        difficulty="Medium",
        max_steps=40,
        initial_state=t2_state,
        target_profit=800.0,
    ))

    # ------------------------------------------------------------------
    # Task 3: Hard — Luxury Logistics
    # ------------------------------------------------------------------
    t3_state = State(
        inventory={},
        pending_orders=[
            Order(id=f"h_{i}", product_id="widget_c", quantity=2, price_per_unit=550.0, deadline=20 + i * 2)
            for i in range(5)
        ],
        balance=2500.0,
        warehouse_capacity=30,   # Widget C = 15 vol each, so max 2 units at a time
    )
    tasks.append(Task(
        id="task_3",
        name="Luxury Logistics",
        description=(
            "High-value Widget C orders with zero starting stock. "
            "Widget C has a 14-day lead time and 15 cubic units volume. "
            "The warehouse only holds 30 cubic units — stagger reorders carefully."
        ),
        difficulty="Hard",
        max_steps=60,
        initial_state=t3_state,
        target_profit=2500.0,
    ))

    # ------------------------------------------------------------------
    # Task 4: Expert — Black Swan
    # ------------------------------------------------------------------
    t4_state = State(
        inventory={"widget_a": 50},
        pending_orders=[
            Order(id=f"ex_{i}", product_id="widget_b", quantity=5, price_per_unit=130.0, deadline=15 + i * 3)
            for i in range(10)
        ],
        balance=3000.0,
        warehouse_capacity=1500.0,
        active_events=[],
    )
    tasks.append(Task(
        id="task_4",
        name="Expert: Black Swan",
        description=(
            "10 high-volume Widget B orders. Must reorder aggressively (7-day lead time). "
            "A demand spike event fires on day 5 — monitor active_events. "
            "Manage cash flow while holding Widget A stock."
        ),
        difficulty="Expert",
        max_steps=80,
        initial_state=t4_state,
        target_profit=5000.0,
    ))

    # ------------------------------------------------------------------
    # Task 5: Hard — Multi-Hub Distribution
    # ------------------------------------------------------------------
    t5_state = State(
        warehouses={
            "west": {"widget_a": 10, "widget_b": 4, "widget_c": 0},
            "east": {"widget_a": 0, "widget_b": 0, "widget_c": 2},
        },
        warehouse_capacities={"west": 60.0, "east": 60.0},
        pending_orders=[
            Order(id="mh_1", product_id="widget_a", quantity=4, price_per_unit=28.0, deadline=4, warehouse_id="east"),
            Order(id="mh_2", product_id="widget_b", quantity=3, price_per_unit=125.0, deadline=8, warehouse_id="east"),
            Order(id="mh_3", product_id="widget_c", quantity=1, price_per_unit=520.0, deadline=6, warehouse_id="west"),
            Order(id="mh_4", product_id="widget_a", quantity=5, price_per_unit=26.0, deadline=12, warehouse_id="west"),
            Order(id="mh_5", product_id="widget_b", quantity=4, price_per_unit=130.0, deadline=18, warehouse_id="east"),
        ],
        balance=1500.0,
        warehouse_capacity=120.0,
    )
    tasks.append(Task(
        id="task_5",
        name="Multi-Hub Distribution",
        description=(
            "Two regional warehouses (west and east) with 60 cu capacity each and imbalanced stock. "
            "Use transfer_stock to rebalance inventory before tight deadlines and reorder regionally "
            "without overflowing either hub."
        ),
        difficulty="Hard",
        max_steps=45,
        initial_state=t5_state,
        target_profit=1200.0,
    ))

    # ------------------------------------------------------------------
    # Task 6: Expert — Stochastic Supply & Demand
    # ------------------------------------------------------------------
    t6_state = State(
        warehouses={
            "north": {"widget_a": 6, "widget_b": 2, "widget_c": 1},
            "south": {"widget_a": 4, "widget_b": 2, "widget_c": 0},
        },
        warehouse_capacities={"north": 100.0, "south": 100.0},
        pending_orders=[
            Order(id="st_1", product_id="widget_a", quantity=3, price_per_unit=26.0, deadline=6, warehouse_id="north"),
            Order(id="st_2", product_id="widget_b", quantity=2, price_per_unit=125.0, deadline=10, warehouse_id="south"),
            Order(id="st_3", product_id="widget_c", quantity=1, price_per_unit=520.0, deadline=14, warehouse_id="north"),
        ],
        balance=3000.0,
        warehouse_capacity=200.0,
        stochastic_mode=True,
        disruption_prob=0.18,
        demand_arrival_prob=0.55,
        seed=42,
    )
    tasks.append(Task(
        id="task_6",
        name="Stochastic Supply & Demand",
        description=(
            "Multi-warehouse stochastic episode with dynamic customer order arrivals, "
            "supplier disruptions (+2 to +4 days lead time), and temporary warehouse capacity incidents."
        ),
        difficulty="Expert",
        max_steps=60,
        initial_state=t6_state,
        target_profit=2500.0,
    ))

    return tasks


class WarehouseGrader:
    """Evaluates agent performance against a task's target metrics."""

    @staticmethod
    def grade(task: Task, final_state: State) -> float:
        """
        Score the episode from 0.0 to 1.0.

        Formula:
            score = 0.7 * profit_score + 0.3 * fulfillment_rate

        Where:
            profit_score     = clamp(total_profit / target_profit, 0, 1)
            fulfillment_rate = fulfilled_orders / total_orders
        """
        if task.target_profit > 0:
            profit_score = min(1.0, max(0.0, final_state.total_profit / task.target_profit))
        else:
            profit_score = 1.0 if final_state.total_profit >= 0 else 0.0

        total_orders = max(len(task.initial_state.pending_orders), final_state.total_orders_seen)

        if final_state.fulfilled_orders_count > 0 or final_state.expired_orders_count > 0:
            fulfilled_orders = min(total_orders, final_state.fulfilled_orders_count)
        elif final_state.total_orders_seen > 0:
            fulfilled_orders = 0
        else:
            remaining_orders = min(len(final_state.pending_orders), total_orders)
            fulfilled_orders = total_orders - remaining_orders

        fulfillment_rate = fulfilled_orders / total_orders if total_orders > 0 else 1.0

        score = (profit_score * 0.7) + (fulfillment_rate * 0.3)
        return round(score, 4)
