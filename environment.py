import random
from typing import Dict, List, Optional, Tuple

from models import (
    Action,
    ActionType,
    Delivery,
    Event,
    EventType,
    Observation,
    Order,
    Product,
    State,
)


class WarehouseEnv:
    """
    Core simulation engine for the Warehouse Inventory Management environment.

    Key design decisions:
    - Storage costs are applied once per STEP (not once per day). This means
      every action (fulfill, reorder, transfer, wait) incurs a proportional holding cost.
      This is intentional: it discourages holding excess inventory regardless of action.
    - total_profit tracks NET profit: revenue from fulfilled orders minus all costs
      (reorder cost, transfer cost, storage fees, over-capacity penalties, expired-order penalties).
    - Supports both single-warehouse deterministic tasks and multi-warehouse
      stochastic demand / supplier disruption episodes.
    - history[] and step_snapshots[] log events and metrics for debugging and replay.
    """

    PRODUCTS: Dict[str, Product] = {
        "widget_a": Product(id="widget_a", name="Widget A", base_cost=10.0, sale_price=20.0, weight=1.0, volume=2.0, lead_time=3),
        "widget_b": Product(id="widget_b", name="Widget B", base_cost=50.0, sale_price=100.0, weight=2.0, volume=5.0, lead_time=7),
        "widget_c": Product(id="widget_c", name="Widget C", base_cost=200.0, sale_price=450.0, weight=5.0, volume=15.0, lead_time=14),
    }

    STORAGE_COST_PER_UNIT = 0.5
    OVER_CAPACITY_PENALTY = 5.0
    INVALID_ACTION_PENALTY = -10.0
    EXPIRED_ORDER_PENALTY = 20.0

    def __init__(self, initial_state: Optional[State] = None, max_steps: int = 30, seed: Optional[int] = None):
        self._initial_state = initial_state or State()
        self._seed_override = seed
        self.max_steps = max_steps
        self.episode_step = 0
        self._rng = random.Random()
        self._stochastic_order_seq = 0
        self._event_seq = 0
        self._init_state_from_template()

    def _init_state_from_template(self) -> None:
        self._state = self._initial_state.model_copy(deep=True)
        effective_seed = self._seed_override if self._seed_override is not None else self._state.seed
        self._state.seed = effective_seed
        self._rng = random.Random(effective_seed)
        self.episode_step = 0
        self._stochastic_order_seq = 0
        self._event_seq = 0

        if self._state.warehouses:
            # Ensure every warehouse has a capacity entry
            if not self._state.warehouse_capacities:
                per_wh = round(self._state.warehouse_capacity / len(self._state.warehouses), 2)
                self._state.warehouse_capacities = {wh: per_wh for wh in self._state.warehouses}
            else:
                for wh in self._state.warehouses:
                    self._state.warehouse_capacities.setdefault(wh, 100.0)
            self._sync_aggregate_inventory()
            self._state.warehouse_capacity = round(sum(self._state.warehouse_capacities.values()), 2)

        self._state.total_orders_seen = max(self._state.total_orders_seen, len(self._state.pending_orders))
        self._state.step_snapshots = []

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset the environment to its initial state and return the first observation."""
        if seed is not None:
            self._seed_override = seed
        self._init_state_from_template()
        self._log("Environment reset.")
        self._record_snapshot(action_label="reset", reward=0.0, storage_cost=0.0, over_capacity_penalty=0.0, message="Environment reset.")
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
                reward_value, message = self._fulfill_order(action.order_id, action.warehouse_id)

        elif action.action_type == ActionType.REORDER_STOCK:
            if not action.product_id or action.quantity is None:
                reward_value = self.INVALID_ACTION_PENALTY
                message = "REORDER_STOCK requires product_id and quantity."
            else:
                reward_value, message = self._reorder_stock(action.product_id, action.quantity, action.warehouse_id)

        elif action.action_type == ActionType.TRANSFER_STOCK:
            if not action.product_id or action.quantity is None or not action.warehouse_id or not action.target_warehouse_id:
                reward_value = self.INVALID_ACTION_PENALTY
                message = "TRANSFER_STOCK requires product_id, quantity, warehouse_id, and target_warehouse_id."
            else:
                reward_value, message = self._transfer_stock(
                    action.product_id, action.quantity, action.warehouse_id, action.target_warehouse_id
                )

        elif action.action_type == ActionType.WAIT:
            reward_value, message = self._wait_day()

        else:
            reward_value = self.INVALID_ACTION_PENALTY
            message = f"Unknown action type: {action.action_type}"

        # 2. Apply daily holding/storage costs & over-capacity surcharges (every step)
        total_step_cost, base_storage_cost, over_capacity_surcharge, occupancy = self._apply_daily_costs()
        reward_value -= total_step_cost

        # 3. Update net profit tracker
        self._state.total_profit = self._state.total_revenue - self._state.total_cost

        # 4. Check episode termination conditions
        has_future_demand = self._state.stochastic_mode and self._state.demand_arrival_prob > 0.0
        done = (
            self.episode_step >= self.max_steps
            or (
                not has_future_demand
                and not self._state.pending_orders
                and not self._state.upcoming_deliveries
            )
        )
        if done:
            self._state.status = "DONE"
            message += " | Episode complete."

        self._log(f"[Step {self.episode_step}] Action={action.action_type.value} | {message} | Reward={reward_value:.2f}")
        self._record_snapshot(
            action_label=self._format_action(action),
            reward=round(reward_value, 4),
            storage_cost=base_storage_cost,
            over_capacity_penalty=over_capacity_surcharge,
            message=message,
        )

        info = {
            "step": self.episode_step,
            "total_profit": self._state.total_profit,
            "total_revenue": self._state.total_revenue,
            "total_cost": self._state.total_cost,
            "occupancy": occupancy,
            "balance": self._state.balance,
            "storage_cost": base_storage_cost,
            "over_capacity_penalty": over_capacity_surcharge,
            "total_over_capacity_penalties": self._state.over_capacity_penalties,
            "fulfilled_orders_count": self._state.fulfilled_orders_count,
            "expired_orders_count": self._state.expired_orders_count,
            "total_orders_seen": self._state.total_orders_seen,
            "message": message,
        }

        return self._get_observation(message), round(reward_value, 4), done, info

    # -------------------------------------------------------------------------
    # Private action handlers
    # -------------------------------------------------------------------------

    def _fulfill_order(self, order_id: str, warehouse_id: Optional[str] = None) -> Tuple[float, str]:
        """Fulfill a pending customer order. Earns revenue if stock is available."""
        order = next((o for o in self._state.pending_orders if o.id == order_id), None)
        if not order:
            return self.INVALID_ACTION_PENALTY, f"Order '{order_id}' not found in pending orders."

        if self._state.warehouses:
            target_wh = order.warehouse_id
            if warehouse_id is not None:
                if warehouse_id not in self._state.warehouses:
                    return self.INVALID_ACTION_PENALTY, f"Unknown warehouse '{warehouse_id}'."
                if order.warehouse_id is not None and order.warehouse_id != warehouse_id:
                    return (
                        self.INVALID_ACTION_PENALTY,
                        f"Order '{order_id}' must be fulfilled from warehouse '{order.warehouse_id}', not '{warehouse_id}'.",
                    )
                target_wh = warehouse_id

            if target_wh is None:
                # Choose a warehouse with sufficient stock, preferring highest available stock
                candidates = [
                    (wh, inv.get(order.product_id, 0))
                    for wh, inv in self._state.warehouses.items()
                    if inv.get(order.product_id, 0) >= order.quantity
                ]
                if not candidates:
                    total_avail = self._state.inventory.get(order.product_id, 0)
                    return (
                        self.INVALID_ACTION_PENALTY,
                        f"Insufficient stock in any single warehouse for {order.product_id}: need {order.quantity}, total across hubs={total_avail}.",
                    )
                target_wh = max(candidates, key=lambda item: item[1])[0]

            current_stock = self._state.warehouses[target_wh].get(order.product_id, 0)
            if current_stock < order.quantity:
                return (
                    self.INVALID_ACTION_PENALTY,
                    f"Insufficient stock in '{target_wh}' for {order.product_id}: need {order.quantity}, have {current_stock}.",
                )

            self._state.warehouses[target_wh][order.product_id] = current_stock - order.quantity
            self._sync_aggregate_inventory()
            wh_note = f" from '{target_wh}'"
        else:
            current_stock = self._state.inventory.get(order.product_id, 0)
            if current_stock < order.quantity:
                return (
                    self.INVALID_ACTION_PENALTY,
                    f"Insufficient stock for {order.product_id}: need {order.quantity}, have {current_stock}.",
                )
            self._state.inventory[order.product_id] = current_stock - order.quantity
            wh_note = ""

        revenue = order.price_per_unit * order.quantity
        self._state.balance += revenue
        self._state.total_revenue += revenue
        self._state.fulfilled_orders_count += 1

        # Remove the fulfilled order
        self._state.pending_orders = [o for o in self._state.pending_orders if o.id != order_id]

        return revenue, f"Fulfilled order '{order_id}'{wh_note}: +${revenue:.2f} revenue."

    def _reorder_stock(self, product_id: str, quantity: int, warehouse_id: Optional[str] = None) -> Tuple[float, str]:
        """Place a stock reorder. Deducts cost immediately; stock arrives after lead time."""
        if quantity <= 0:
            return self.INVALID_ACTION_PENALTY, "Quantity must be a positive integer."

        product = self.PRODUCTS.get(product_id)
        if not product:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Unknown product '{product_id}'. Valid products: {list(self.PRODUCTS.keys())}",
            )

        if self._state.warehouses:
            dest_wh = warehouse_id or next(iter(self._state.warehouses))
            if dest_wh not in self._state.warehouses:
                return (
                    self.INVALID_ACTION_PENALTY,
                    f"Unknown warehouse '{dest_wh}'. Valid warehouses: {list(self._state.warehouses.keys())}",
                )
        else:
            dest_wh = warehouse_id or "main"

        cost = product.base_cost * quantity
        if self._state.balance < cost:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Insufficient funds: need ${cost:.2f}, have ${self._state.balance:.2f}.",
            )

        extra_lead_time = sum(
            e.extra_lead_time
            for e in self._state.active_events
            if e.type in (EventType.SUPPLIER_DISRUPTION, EventType.DELIVERY_DELAY)
            and (e.impact_product_id is None or e.impact_product_id == product_id)
        )
        effective_lead_time = product.lead_time + extra_lead_time

        # Deduct cost and schedule delivery
        self._state.balance -= cost
        self._state.total_cost += cost
        self._state.reorder_costs += cost
        arrival_day = self._state.day + effective_lead_time
        delivery = Delivery(
            product_id=product_id,
            quantity=quantity,
            arrival_day=arrival_day,
            cost=cost,
            warehouse_id=dest_wh,
            delayed_days=extra_lead_time,
        )
        self._state.upcoming_deliveries.append(delivery)

        delay_note = f" (+{extra_lead_time}d disruption delay)" if extra_lead_time > 0 else ""
        wh_note = f" to '{dest_wh}'" if self._state.warehouses else ""
        return -1.0, (
            f"Reordered {quantity}x {product_id}{wh_note} for ${cost:.2f}. "
            f"Arriving on day {arrival_day} (lead time: {effective_lead_time} days{delay_note})."
        )

    def _transfer_stock(
        self,
        product_id: str,
        quantity: int,
        warehouse_id: str,
        target_warehouse_id: str,
    ) -> Tuple[float, str]:
        """Transfer stock between warehouses in multi-warehouse mode."""
        if not self._state.warehouses:
            return self.INVALID_ACTION_PENALTY, "TRANSFER_STOCK is only supported in multi-warehouse tasks."

        if quantity <= 0:
            return self.INVALID_ACTION_PENALTY, "Quantity must be a positive integer."

        if product_id not in self.PRODUCTS:
            return self.INVALID_ACTION_PENALTY, f"Unknown product '{product_id}'."

        if warehouse_id not in self._state.warehouses or target_warehouse_id not in self._state.warehouses:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Invalid warehouse IDs. Valid warehouses: {list(self._state.warehouses.keys())}",
            )

        if warehouse_id == target_warehouse_id:
            return self.INVALID_ACTION_PENALTY, "Source and target warehouses must be different."

        available = self._state.warehouses[warehouse_id].get(product_id, 0)
        if available < quantity:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Insufficient stock in '{warehouse_id}' to transfer {quantity}x {product_id} (have {available}).",
            )

        transfer_cost = round(1.0 + 0.25 * quantity, 4)
        if self._state.balance < transfer_cost:
            return (
                self.INVALID_ACTION_PENALTY,
                f"Insufficient funds for transfer fee ${transfer_cost:.2f} (balance ${self._state.balance:.2f}).",
            )

        self._state.warehouses[warehouse_id][product_id] = available - quantity
        self._state.warehouses[target_warehouse_id][product_id] = (
            self._state.warehouses[target_warehouse_id].get(product_id, 0) + quantity
        )
        self._sync_aggregate_inventory()

        self._state.balance -= transfer_cost
        self._state.total_cost += transfer_cost

        return -transfer_cost, (
            f"Transferred {quantity}x {product_id} from '{warehouse_id}' to '{target_warehouse_id}' "
            f"(fee: ${transfer_cost:.2f})."
        )

    def _wait_day(self) -> Tuple[float, str]:
        """Advance simulation by one day. Deliveries arrive, orders may expire."""
        self._state.day += 1
        penalty = 0.0
        parts = []

        # Trigger deterministic or stochastic events
        event_msg = self._generate_possible_event()
        if event_msg:
            parts.append(event_msg)

        # Generate stochastic demand arrivals if enabled
        if self._state.stochastic_mode and self._state.demand_arrival_prob > 0.0:
            demand_msg = self._generate_stochastic_demand()
            if demand_msg:
                parts.append(demand_msg)

        # Process arriving deliveries
        arrived = [d for d in self._state.upcoming_deliveries if d.arrival_day <= self._state.day]
        for d in arrived:
            if self._state.warehouses:
                dest_wh = d.warehouse_id if d.warehouse_id in self._state.warehouses else next(iter(self._state.warehouses))
                self._state.warehouses[dest_wh][d.product_id] = (
                    self._state.warehouses[dest_wh].get(d.product_id, 0) + d.quantity
                )
            else:
                self._state.inventory[d.product_id] = (
                    self._state.inventory.get(d.product_id, 0) + d.quantity
                )
        if arrived and self._state.warehouses:
            self._sync_aggregate_inventory()

        self._state.upcoming_deliveries = [
            d for d in self._state.upcoming_deliveries if d.arrival_day > self._state.day
        ]
        if arrived:
            parts.append(f"{len(arrived)} delivery/deliveries arrived.")

        # Expire overdue orders (deadline is the LAST valid day; expires on day > deadline)
        expired = [o for o in self._state.pending_orders if o.deadline < self._state.day]
        if expired:
            order_penalty = len(expired) * self.EXPIRED_ORDER_PENALTY
            penalty -= order_penalty
            self._state.total_cost += order_penalty
            self._state.expired_order_penalties += order_penalty
            self._state.expired_orders_count += len(expired)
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
        """Generate deterministic day-5 events or stochastic disruption/demand events."""
        msgs: List[str] = []

        if self._state.day == 5 and not any(e.id == "e1" for e in self._state.active_events):
            event = Event(
                id="e1",
                type=EventType.DEMAND_SPIKE,
                description="Widget A is trending! Demand spike in effect.",
                impact_product_id="widget_a",
                multiplier=2.0,
                duration=3,
            )
            self._state.active_events.append(event)
            msgs.append("EVENT: Demand Spike — Widget A prices doubled for 3 days!")

        if self._state.stochastic_mode:
            # Supplier disruption check
            has_disruption = any(e.type == EventType.SUPPLIER_DISRUPTION for e in self._state.active_events)
            if not has_disruption and self._state.disruption_prob > 0.0 and self._rng.random() < self._state.disruption_prob:
                self._event_seq += 1
                pid = self._rng.choice(list(self.PRODUCTS.keys()))
                extra_days = self._rng.randint(2, 4)
                duration = self._rng.randint(2, 3)
                event = Event(
                    id=f"disrupt_{self._event_seq}",
                    type=EventType.SUPPLIER_DISRUPTION,
                    description=f"Supplier port congestion delaying {pid} shipments by +{extra_days} days.",
                    impact_product_id=pid,
                    multiplier=1.0,
                    duration=duration,
                    extra_lead_time=extra_days,
                )
                self._state.active_events.append(event)
                # Also delay any matching in-transit deliveries by 1 day
                delayed_count = 0
                for d in self._state.upcoming_deliveries:
                    if d.product_id == pid and d.delayed_days == 0:
                        d.arrival_day += 1
                        d.delayed_days += 1
                        delayed_count += 1
                msgs.append(
                    f"EVENT: Supplier Disruption on {pid} (+{extra_days}d lead time for {duration}d"
                    + (f", delayed {delayed_count} in-transit shipment(s)" if delayed_count else "")
                    + ")."
                )

            # Occasional warehouse capacity incident in stochastic mode
            has_incident = any(e.type == EventType.WAREHOUSE_INCIDENT for e in self._state.active_events)
            if not has_incident and self._rng.random() < (self._state.disruption_prob * 0.4):
                self._event_seq += 1
                wh = self._rng.choice(list(self._state.warehouses.keys())) if self._state.warehouses else None
                event = Event(
                    id=f"incident_{self._event_seq}",
                    type=EventType.WAREHOUSE_INCIDENT,
                    description=f"Aisle maintenance in {wh or 'main warehouse'}: temporary 75% capacity.",
                    multiplier=0.75,
                    duration=2,
                    affected_warehouse_id=wh,
                )
                self._state.active_events.append(event)
                msgs.append(f"EVENT: Warehouse Incident in {wh or 'main'} (capacity at 75% for 2 days).")

        return " ".join(msgs)

    def _generate_stochastic_demand(self) -> str:
        """Generate stochastic incoming customer orders on the current day."""
        if self._rng.random() >= self._state.demand_arrival_prob:
            return ""

        created: List[Order] = []
        # Up to 2 orders if a demand spike is active
        num_orders = 2 if any(e.type == EventType.DEMAND_SPIKE for e in self._state.active_events) else 1
        for _ in range(num_orders):
            self._stochastic_order_seq += 1
            pid = self._rng.choices(["widget_a", "widget_b", "widget_c"], weights=[0.5, 0.35, 0.15], k=1)[0]
            prod = self.PRODUCTS[pid]
            if pid == "widget_a":
                qty = self._rng.randint(2, 5)
            elif pid == "widget_b":
                qty = self._rng.randint(1, 3)
            else:
                qty = 1

            spike = next(
                (
                    e for e in self._state.active_events
                    if e.type == EventType.DEMAND_SPIKE and (e.impact_product_id is None or e.impact_product_id == pid)
                ),
                None,
            )
            price = round(prod.sale_price * 1.2 * (spike.multiplier if spike else 1.0), 2)
            urgency_slack = self._rng.randint(3, 6) if spike else self._rng.randint(4, 8)
            deadline = min(self.max_steps, self._state.day + prod.lead_time + urgency_slack)
            wh = self._rng.choice(list(self._state.warehouses.keys())) if self._state.warehouses else None

            order = Order(
                id=f"dyn_{self._state.day}_{self._stochastic_order_seq}",
                product_id=pid,
                quantity=qty,
                price_per_unit=price,
                deadline=deadline,
                priority=2 if spike else 1,
                warehouse_id=wh,
            )
            self._state.pending_orders.append(order)
            self._state.total_orders_seen += 1
            created.append(order)

        desc = ", ".join(f"{o.id}({o.quantity}x {o.product_id}@{o.warehouse_id or 'main'})" for o in created)
        return f"New stochastic order(s): {desc}."

    def _process_events(self) -> None:
        """Tick down event durations and remove expired events."""
        for event in self._state.active_events:
            event.duration -= 1
        self._state.active_events = [e for e in self._state.active_events if e.duration >= 0]

    def _sync_aggregate_inventory(self) -> None:
        """Recompute total inventory across all warehouses."""
        agg: Dict[str, int] = {}
        for inv in self._state.warehouses.values():
            for pid, qty in inv.items():
                if qty > 0:
                    agg[pid] = agg.get(pid, 0) + qty
        self._state.inventory = agg

    def _compute_occupancy_map(self) -> Dict[str, float]:
        """Compute volumetric occupancy per warehouse (or {'main': occupancy})."""
        if self._state.warehouses:
            return {
                wh: round(
                    sum(
                        inv.get(pid, 0) * self.PRODUCTS[pid].volume
                        for pid in inv
                        if pid in self.PRODUCTS
                    ),
                    2,
                )
                for wh, inv in self._state.warehouses.items()
            }
        occ = sum(
            self._state.inventory.get(pid, 0) * self.PRODUCTS[pid].volume
            for pid in self._state.inventory
            if pid in self.PRODUCTS
        )
        return {"main": round(occ, 2)}

    def _effective_capacity_for(self, warehouse_id: str, base_capacity: float) -> float:
        """Apply any active WAREHOUSE_INCIDENT capacity reductions."""
        cap = base_capacity
        for event in self._state.active_events:
            if event.type == EventType.WAREHOUSE_INCIDENT:
                if event.affected_warehouse_id is None or event.affected_warehouse_id == warehouse_id:
                    cap *= event.multiplier
        return max(1.0, round(cap, 2))

    def _apply_daily_costs(self) -> Tuple[float, float, float, float]:
        """
        Compute and deduct storage costs and over-capacity penalties.

        Returns:
            (total_step_cost, base_storage_cost, over_capacity_surcharge, total_occupancy)
        """
        occ_map = self._compute_occupancy_map()
        total_occupancy = sum(occ_map.values())

        # Base storage cost (scaled per cubic unit per step)
        base_cost = total_occupancy * (self.STORAGE_COST_PER_UNIT / 10.0)

        # Over-capacity surcharge (per-warehouse when multi-warehouse)
        surcharge = 0.0
        if self._state.warehouses:
            for wh, occ in occ_map.items():
                base_cap = self._state.warehouse_capacities.get(wh, self._state.warehouse_capacity)
                eff_cap = self._effective_capacity_for(wh, base_cap)
                if occ > eff_cap:
                    surcharge += (occ - eff_cap) * self.OVER_CAPACITY_PENALTY
        else:
            eff_cap = self._effective_capacity_for("main", self._state.warehouse_capacity)
            if total_occupancy > eff_cap:
                surcharge += (total_occupancy - eff_cap) * self.OVER_CAPACITY_PENALTY

        total_cost = base_cost + surcharge
        self._state.balance -= total_cost
        self._state.total_cost += total_cost
        self._state.storage_costs += base_cost
        self._state.over_capacity_penalties += surcharge
        return round(total_cost, 4), round(base_cost, 4), round(surcharge, 4), round(total_occupancy, 2)

    def _get_observation(self, message: str) -> Observation:
        """Build and return the current observation from the internal state."""
        occ_map = self._compute_occupancy_map()
        total_occupancy = round(sum(occ_map.values()), 2)
        return Observation(
            day=self._state.day,
            inventory=dict(self._state.inventory),
            pending_orders=list(self._state.pending_orders),
            upcoming_deliveries=list(self._state.upcoming_deliveries),
            active_events=list(self._state.active_events),
            balance=round(self._state.balance, 4),
            warehouse_capacity=self._state.warehouse_capacity,
            current_occupancy=total_occupancy,
            message=message,
            warehouses={wh: dict(inv) for wh, inv in self._state.warehouses.items()},
            warehouse_capacities=dict(self._state.warehouse_capacities),
            warehouse_occupancies=occ_map if self._state.warehouses else {},
            total_profit=round(self._state.total_profit, 4),
            over_capacity_penalties=round(self._state.over_capacity_penalties, 4),
            fulfilled_orders_count=self._state.fulfilled_orders_count,
            expired_orders_count=self._state.expired_orders_count,
        )

    def _format_action(self, action: Action) -> str:
        if action.action_type == ActionType.FULFILL_ORDER:
            return f"fulfill_order({action.order_id})"
        if action.action_type == ActionType.REORDER_STOCK:
            wh = f"@{action.warehouse_id}" if action.warehouse_id else ""
            return f"reorder_stock({action.quantity}x {action.product_id}{wh})"
        if action.action_type == ActionType.TRANSFER_STOCK:
            return f"transfer_stock({action.quantity}x {action.product_id}: {action.warehouse_id}->{action.target_warehouse_id})"
        return "wait()"

    def _record_snapshot(
        self,
        action_label: str,
        reward: float,
        storage_cost: float,
        over_capacity_penalty: float,
        message: str,
    ) -> None:
        occ_map = self._compute_occupancy_map()
        self._state.step_snapshots.append({
            "step": self.episode_step,
            "day": self._state.day,
            "action": action_label,
            "reward": reward,
            "balance": round(self._state.balance, 2),
            "total_profit": round(self._state.total_profit, 2),
            "total_revenue": round(self._state.total_revenue, 2),
            "total_cost": round(self._state.total_cost, 2),
            "occupancy": round(sum(occ_map.values()), 2),
            "capacity": self._state.warehouse_capacity,
            "warehouse_occupancies": occ_map,
            "inventory": dict(self._state.inventory),
            "pending_orders": len(self._state.pending_orders),
            "upcoming_deliveries": len(self._state.upcoming_deliveries),
            "active_events": [e.type.value for e in self._state.active_events],
            "fulfilled_orders": self._state.fulfilled_orders_count,
            "expired_orders": self._state.expired_orders_count,
            "storage_cost": storage_cost,
            "over_capacity_penalty": over_capacity_penalty,
            "message": message,
        })

    def _log(self, entry: str) -> None:
        """Append an entry to the state history log."""
        self._state.history.append(entry)
