import json
from typing import Dict, List, Tuple
from models import Action, ActionType, Observation, State, Product, Order, Delivery, Reward, Event, EventType


class WarehouseEnv:
    """
    Core simulation engine for the Warehouse Inventory Management environment.

    Key design decisions:
    - Storage costs are applied once per STEP (not once per day). This means
      every action (fulfill, reorder, wait) incurs a proportional holding cost.
      This is intentional: it discourages holding excess inventory regardless of action.
    - total_profit tracks NET profit: revenue from fulfilled orders minus all costs
      (reorder cost, storage fees, over-capacity penalties, expired-order penalties).
    - history[] logs every meaningful event for agent debugging and replay.
    """

    PRODUCTS: Dict[str, Product] = {
        "widget_a": Product(id="widget_a", name="Widget A", base_cost=10.0, sale_price=20.0, weight=1.0, volume=2.0, lead_time=3),
        "widget_b": Product(id="widget_b", name="Widget B", base_cost=50.0, sale_price=100.0, weight=2.0, volume=5.0, lead_time=7),
        "widget_c": Product(id="widget_c", name="Widget C", base_cost=200.0, sale_price=450.0, weight=5.0, volume=15.0, lead_time=14),
    }

    STORAGE_COST_PER_UNIT = 0.5
    OVER_CAPACITY_PENALTY = 5.0
    INVALID_ACTION_PENALTY = -10.0

    def __init__(self, initial_state: State = None, max_steps: int = 30):
        self._initial_state = initial_state or State()
        self._state = self._initial_state.model_copy(deep=True)
        self.max_steps = max_steps
        self.episode_step = 0

    def reset(self) -> Observation:
        """Reset the environment to its initial state and return the first observation."""
        self._state = self._initial_state.model_copy(deep=True)
        self.episode_step = 0
        self._log("Environment reset.")
        return self._get_observation("Environment reset. Ready for agent.")

    def state(self) -> State:
        """Return a copy of the current internal state (read-only snapshot)."""
        return self._state.model_copy(deep=True)

    def step(self, action: Action) -> Tuple[Observation, float, bool, dict]:
        """
        Process one agent action and advance the environment by one step.

        Returns:
            observation: The new state observation.
            reward: The scalar reward for this step.
            done: Whether the episode has ended.
            info: A dict with diagnostic information.
        """
        self.episode_step += 1
        reward_value = 0.0
        message = ""

        # 0. Process Active Events (tick down durations, remove expired)
        self._process_events()

        # 1. Process the Agent's Action
        if action.action_type == ActionType.FULFILL_ORDER:
            if not action.order_id:
                reward_value = self.INVALID_ACTION_PENALTY
                message = "FULFILL_ORDER requires an order_id."
            else:
                reward_value, message = self._fulfill_order(action.order_id)

        elif action.action_type == ActionType.REORDER_STOCK:
            if not action.product_id or not action.quantity:
                reward_value = self.INVALID_ACTION_PENALTY
                message = "REORDER_STOCK requires product_id and quantity."
            else:
                reward_value, message = self._reorder_stock(action.product_id, action.quantity)

        elif action.action_type == ActionType.WAIT:
            reward_value, message = self._wait_day()

        else:
            reward_value = self.INVALID_ACTION_PENALTY
            message = f"Unknown action type: {action.action_type}"

        # 2. Apply daily holding/storage costs (always happens every step)
        storage_cost, occupancy = self._apply_daily_costs()
        reward_value -= storage_cost

        # 3. Update net profit tracker
        self._state.total_profit = self._state.total_revenue - self._state.total_cost

        # 4. Update balance with this step's reward contribution already done inline
        # (balance is mutated directly in each sub-method)

        # 5. Check episode termination conditions
        done = (
            self.episode_step >= self.max_steps
            or (
                not self._state.pending_orders
                and not self._state.upcoming_deliveries
            )
        )
        if done:
            self._state.status = "DONE"
            message += " | Episode complete."

        self._log(f"[Step {self.episode_step}] Action={action.action_type.value} | {message} | Reward={reward_value:.2f}")

        info = {
            "step": self.episode_step,
            "total_profit": self._state.total_profit,
            "total_revenue": self._state.total_revenue,
            "total_cost": self._state.total_cost,
            "occupancy": occupancy,
            "balance": self._state.balance,
            "message": message,
        }

        return self._get_observation(message), round(reward_value, 4), done, info

    # -------------------------------------------------------------------------
    # Private action handlers
    # -------------------------------------------------------------------------

    def _fulfill_order(self, order_id: str) -> Tuple[float, str]:
        """Fulfill a pending customer order. Earns revenue if stock is available."""
        order = next((o for o in self._state.pending_orders if o.id == order_id), None)
        if not order:
            return self.INVALID_ACTION_PENALTY, f"Order '{order_id}' not found in pending orders."

        current_stock = self._state.inventory.get(order.product_id, 0)
        if current_stock < order.quantity:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Insufficient stock for {order.product_id}: need {order.quantity}, have {current_stock}.",
            )

        # Deduct inventory and credit revenue
        self._state.inventory[order.product_id] -= current_stock if current_stock > 0 else 0
        self._state.inventory[order.product_id] = current_stock - order.quantity

        revenue = order.price_per_unit * order.quantity
        self._state.balance += revenue
        self._state.total_revenue += revenue

        # Remove the fulfilled order
        self._state.pending_orders = [o for o in self._state.pending_orders if o.id != order_id]

        return revenue, f"Fulfilled order '{order_id}': +${revenue:.2f} revenue."

    def _reorder_stock(self, product_id: str, quantity: int) -> Tuple[float, str]:
        """Place a stock reorder. Deducts cost immediately; stock arrives after lead time."""
        if quantity <= 0:
            return self.INVALID_ACTION_PENALTY, "Quantity must be a positive integer."

        product = self.PRODUCTS.get(product_id)
        if not product:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Unknown product '{product_id}'. Valid products: {list(self.PRODUCTS.keys())}",
            )

        cost = product.base_cost * quantity
        if self._state.balance < cost:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Insufficient funds: need ${cost:.2f}, have ${self._state.balance:.2f}.",
            )

        # Deduct cost and schedule delivery
        self._state.balance -= cost
        self._state.total_cost += cost
        arrival_day = self._state.day + product.lead_time
        delivery = Delivery(
            product_id=product_id,
            quantity=quantity,
            arrival_day=arrival_day,
            cost=cost,
        )
        self._state.upcoming_deliveries.append(delivery)

        return -1.0, (
            f"Reordered {quantity}x {product_id} for ${cost:.2f}. "
            f"Arriving on day {arrival_day} (lead time: {product.lead_time} days)."
        )

    def _wait_day(self) -> Tuple[float, str]:
        """Advance simulation by one day. Deliveries arrive, orders may expire."""
        self._state.day += 1
        penalty = 0.0
        parts = []

        # Trigger possible stochastic events
        event_msg = self._generate_possible_event()
        if event_msg:
            parts.append(event_msg)

        # Process arriving deliveries
        arrived = [d for d in self._state.upcoming_deliveries if d.arrival_day <= self._state.day]
        for d in arrived:
            self._state.inventory[d.product_id] = (
                self._state.inventory.get(d.product_id, 0) + d.quantity
            )
        self._state.upcoming_deliveries = [
            d for d in self._state.upcoming_deliveries if d.arrival_day > self._state.day
        ]
        if arrived:
            parts.append(f"{len(arrived)} delivery/deliveries arrived.")

        # Expire overdue orders (deadline is the LAST valid day; expires on day > deadline)
        expired = [o for o in self._state.pending_orders if o.deadline < self._state.day]
        if expired:
            order_penalty = len(expired) * 20.0
            penalty -= order_penalty
            self._state.total_cost += order_penalty
            self._state.balance -= order_penalty
            self._state.pending_orders = [
                o for o in self._state.pending_orders if o.deadline >= self._state.day
            ]
            parts.append(f"{len(expired)} order(s) expired (-${order_penalty:.2f} penalty).")

        msg = f"Advanced to day {self._state.day}. " + " ".join(parts)
        return penalty, msg

    # -------------------------------------------------------------------------
    # Private helpers
    # -------------------------------------------------------------------------

    def _generate_possible_event(self) -> str:
        """Generate deterministic events at specific simulation days."""
        if self._state.day == 5:
            # Check we haven't already added this event
            if not any(e.id == "e1" for e in self._state.active_events):
                event = Event(
                    id="e1",
                    type=EventType.DEMAND_SPIKE,
                    description="Widget A is trending! Demand spike in effect.",
                    impact_product_id="widget_a",
                    multiplier=2.0,
                    duration=3,
                )
                self._state.active_events.append(event)
                return "EVENT: Demand Spike — Widget A prices doubled for 3 days!"
        return ""

    def _process_events(self):
        """Tick down event durations and remove expired events."""
        for event in self._state.active_events:
            event.duration -= 1
        self._state.active_events = [e for e in self._state.active_events if e.duration >= 0]

    def _apply_daily_costs(self) -> Tuple[float, float]:
        """
        Compute and deduct storage costs based on current inventory occupancy.
        Also applies over-capacity penalties if the warehouse is over-full.

        Returns:
            (cost_deducted, current_occupancy_in_cubic_units)
        """
        occupancy = sum(
            self._state.inventory.get(pid, 0) * self.PRODUCTS[pid].volume
            for pid in self._state.inventory
            if pid in self.PRODUCTS  # guard against unknown product IDs in inventory
        )

        # Base storage cost (scaled per cubic unit per step)
        cost = occupancy * (self.STORAGE_COST_PER_UNIT / 10.0)

        # Over-capacity surcharge
        if occupancy > self._state.warehouse_capacity:
            overcapacity = occupancy - self._state.warehouse_capacity
            surcharge = overcapacity * self.OVER_CAPACITY_PENALTY
            cost += surcharge

        self._state.balance -= cost
        self._state.total_cost += cost
        return round(cost, 4), round(occupancy, 2)

    def _get_observation(self, message: str) -> Observation:
        """Build and return the current observation from the internal state."""
        occupancy = sum(
            self._state.inventory.get(pid, 0) * self.PRODUCTS[pid].volume
            for pid in self._state.inventory
            if pid in self.PRODUCTS
        )
        return Observation(
            day=self._state.day,
            inventory=dict(self._state.inventory),
            pending_orders=list(self._state.pending_orders),
            upcoming_deliveries=list(self._state.upcoming_deliveries),
            active_events=list(self._state.active_events),
            balance=round(self._state.balance, 4),
            warehouse_capacity=self._state.warehouse_capacity,
            current_occupancy=round(occupancy, 2),
            message=message,
        )

    def _log(self, entry: str):
        """Append an entry to the state history log."""
        self._state.history.append(entry)
