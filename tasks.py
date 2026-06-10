from typing import List
from models import State, Order, Task


def create_tasks() -> List[Task]:
    """
    Create all benchmark tasks with pre-defined initial states.

    Task Difficulty Ladder:
        task_1 (Easy)   - Stock already available, just fulfill.
        task_2 (Medium) - Low stock, must reorder and track lead times.
        task_3 (Hard)   - Zero stock, luxury items, tight warehouse.
        task_4 (Expert) - High volume + volumetric limits + dynamic events.
    """
    tasks = []

    # ------------------------------------------------------------------
    # Task 1: Easy — Basic Fulfillment
    # Starting stock covers all orders. Agent just needs to fulfill them
    # before their deadlines.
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
    # Low initial stock. Agent must reorder, wait for deliveries (3–14 days),
    # then fulfill high-value orders before deadlines.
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
    # Zero starting stock. All orders are for Widget C (heaviest, largest,
    # 14-day lead time). Tiny warehouse (30 cubic units). Agent must
    # stagger reorders to avoid over-capacity.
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
    # High order volume (10 orders for Widget B, each qty=5).
    # Large volumetric capacity, but Widget B has 5 vol/unit so 50 units
    # = 250 cubic units per reorder. Watch for the demand spike on day 5.
    # ------------------------------------------------------------------
    t4_state = State(
        inventory={"widget_a": 50},
        pending_orders=[
            Order(id=f"ex_{i}", product_id="widget_b", quantity=5, price_per_unit=130.0, deadline=15 + i * 3)
            for i in range(10)
        ],
        balance=3000.0,
        warehouse_capacity=1500.0,  # Volumetric (cubic units)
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
            profit_score    = clamp(total_profit / target_profit, 0, 1)
            fulfillment_rate = orders_fulfilled / total_orders

        Args:
            task:        The task definition (contains target_profit and initial orders).
            final_state: The environment state at the end of the episode.

        Returns:
            A float in [0.0, 1.0].
        """
        # Profit component (clamped so we don't exceed 1.0 even if agent over-performs)
        if task.target_profit > 0:
            profit_score = min(1.0, max(0.0, final_state.total_profit / task.target_profit))
        else:
            profit_score = 1.0 if final_state.total_profit >= 0 else 0.0

        # Fulfillment rate: compare initial order count to remaining orders
        total_orders = len(task.initial_state.pending_orders)
        remaining_orders = len(final_state.pending_orders)

        # Guard: remaining cannot exceed total (safety check)
        remaining_orders = min(remaining_orders, total_orders)
        fulfilled_orders = total_orders - remaining_orders
        fulfillment_rate = fulfilled_orders / total_orders if total_orders > 0 else 1.0

        score = (profit_score * 0.7) + (fulfillment_rate * 0.3)
        return round(score, 4)
