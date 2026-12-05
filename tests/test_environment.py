import pytest

from environment import WarehouseEnv
from models import Action, ActionType, Event, EventType, Order, State


def test_fulfill_order_updates_inventory_balance_and_profit():
    state = State(
        inventory={"widget_a": 5},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=2, price_per_unit=25.0, deadline=5)],
        balance=100.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=10)
    obs = env.reset()
    assert obs.current_occupancy == 10.0

    obs, reward, done, info = env.step(Action(action_type=ActionType.FULFILL_ORDER, order_id="o1"))
    # Remaining inventory: 3x widget_a -> 6 cu -> storage cost = 0.05 * 6 = 0.30
    assert obs.inventory["widget_a"] == 3
    assert len(obs.pending_orders) == 0
    assert done is True
    assert reward == pytest.approx(50.0 - 0.30, abs=1e-4)
    assert info["total_profit"] == pytest.approx(49.70, abs=1e-4)
    assert info["fulfilled_orders_count"] == 1


def test_invalid_actions_incur_penalty():
    state = State(
        inventory={"widget_a": 1},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=3, price_per_unit=25.0, deadline=5)],
        balance=50.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=10)
    env.reset()

    # Missing order_id
    _, r1, _, _ = env.step(Action(action_type=ActionType.FULFILL_ORDER))
    assert r1 == pytest.approx(-10.0 - 0.10, abs=1e-4)

    # Insufficient stock
    _, r2, _, _ = env.step(Action(action_type=ActionType.FULFILL_ORDER, order_id="o1"))
    assert r2 == pytest.approx(-10.0 - 0.10, abs=1e-4)

    # Unknown product
    _, r3, _, _ = env.step(Action(action_type=ActionType.REORDER_STOCK, product_id="widget_z", quantity=2))
    assert r3 == pytest.approx(-10.0 - 0.10, abs=1e-4)

    # Insufficient funds (10 * $200 = $2000 > $50)
    _, r4, _, _ = env.step(Action(action_type=ActionType.REORDER_STOCK, product_id="widget_c", quantity=10))
    assert r4 == pytest.approx(-10.0 - 0.10, abs=1e-4)

    # Transfer in single-warehouse mode
    _, r5, _, _ = env.step(
        Action(
            action_type=ActionType.TRANSFER_STOCK,
            product_id="widget_a",
            quantity=1,
            warehouse_id="a",
            target_warehouse_id="b",
        )
    )
    assert r5 == pytest.approx(-10.0 - 0.10, abs=1e-4)


def test_lead_times_and_delivery_arrival():
    state = State(
        inventory={},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=2, price_per_unit=30.0, deadline=10)],
        balance=500.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=15)
    env.reset()

    obs, reward, _, _ = env.step(Action(action_type=ActionType.REORDER_STOCK, product_id="widget_a", quantity=2))
    assert reward == pytest.approx(-1.0, abs=1e-4)
    assert len(obs.upcoming_deliveries) == 1
    assert obs.upcoming_deliveries[0].arrival_day == 3

    # Wait days 1 and 2: delivery should still be in transit
    obs, _, _, _ = env.step(Action(action_type=ActionType.WAIT))
    assert obs.day == 1 and obs.inventory.get("widget_a", 0) == 0
    obs, _, _, _ = env.step(Action(action_type=ActionType.WAIT))
    assert obs.day == 2 and obs.inventory.get("widget_a", 0) == 0

    # Day 3: delivery arrives
    obs, _, _, _ = env.step(Action(action_type=ActionType.WAIT))
    assert obs.day == 3
    assert obs.inventory["widget_a"] == 2
    assert len(obs.upcoming_deliveries) == 0


def test_order_expiry_on_day_after_deadline():
    state = State(
        inventory={},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=1, price_per_unit=20.0, deadline=1)],
        balance=200.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=5)
    env.reset()

    # Day 1 == deadline: NOT expired yet
    obs, reward, done, _ = env.step(Action(action_type=ActionType.WAIT))
    assert obs.day == 1
    assert len(obs.pending_orders) == 1
    assert reward == pytest.approx(0.0, abs=1e-4)
    assert done is False

    # Day 2 > deadline: expires with -$20 penalty
    obs, reward, done, info = env.step(Action(action_type=ActionType.WAIT))
    assert obs.day == 2
    assert len(obs.pending_orders) == 0
    assert reward == pytest.approx(-20.0, abs=1e-4)
    assert info["expired_orders_count"] == 1
    assert done is True


def test_volumetric_capacity_and_over_capacity_surcharge():
    # 3x widget_c = 45 cu; capacity = 30 cu -> 15 cu over capacity
    # storage cost = 45 * 0.05 = 2.25; surcharge = 15 * 5.0 = 75.0
    state = State(
        inventory={"widget_c": 3},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=1, price_per_unit=20.0, deadline=10)],
        balance=500.0,
        warehouse_capacity=30.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=10)
    env.reset()

    obs, reward, _, info = env.step(Action(action_type=ActionType.WAIT))
    assert obs.current_occupancy == 45.0
    assert info["storage_cost"] == pytest.approx(2.25, abs=1e-4)
    assert info["over_capacity_penalty"] == pytest.approx(75.0, abs=1e-4)
    assert reward == pytest.approx(-77.25, abs=1e-4)


def test_demand_spike_fires_on_day_5():
    state = State(
        inventory={"widget_a": 1},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=1, price_per_unit=20.0, deadline=10)],
        balance=200.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=10)
    env.reset()

    for _ in range(5):
        obs, _, _, _ = env.step(Action(action_type=ActionType.WAIT))

    assert obs.day == 5
    assert any(e.type == EventType.DEMAND_SPIKE and e.impact_product_id == "widget_a" for e in obs.active_events)


def test_multi_warehouse_transfer_and_per_hub_capacity():
    state = State(
        warehouses={"west": {"widget_a": 6}, "east": {"widget_a": 0}},
        warehouse_capacities={"west": 10.0, "east": 20.0},
        pending_orders=[
            Order(id="east_ord", product_id="widget_a", quantity=2, price_per_unit=30.0, deadline=5, warehouse_id="east")
        ],
        balance=200.0,
        warehouse_capacity=30.0,
    )
    env = WarehouseEnv(initial_state=state, max_steps=10)
    obs = env.reset()
    # west has 6x widget_a = 12 cu > 10 cu capacity (2 cu over -> $10 surcharge on step)
    assert obs.warehouse_occupancies["west"] == 12.0

    # Cannot fulfill east_ord directly from west
    _, bad_reward, _, _ = env.step(
        Action(action_type=ActionType.FULFILL_ORDER, order_id="east_ord", warehouse_id="west")
    )
    assert bad_reward < -10.0

    # Transfer 2x widget_a from west to east: west drops to 8 cu (<= 10 cu), east rises to 4 cu (<= 20 cu)
    obs, _, _, info = env.step(
        Action(
            action_type=ActionType.TRANSFER_STOCK,
            product_id="widget_a",
            quantity=2,
            warehouse_id="west",
            target_warehouse_id="east",
        )
    )
    assert obs.warehouses["west"]["widget_a"] == 4
    assert obs.warehouses["east"]["widget_a"] == 2
    assert info["over_capacity_penalty"] == 0.0

    # Fulfill east_ord cleanly
    obs, reward, done, _ = env.step(Action(action_type=ActionType.FULFILL_ORDER, order_id="east_ord"))
    assert reward > 50.0
    assert done is True


def test_supplier_disruption_extends_lead_time_and_stochastic_seed_reproducible():
    disrupted_state = State(
        inventory={},
        pending_orders=[Order(id="o1", product_id="widget_a", quantity=1, price_per_unit=30.0, deadline=20)],
        active_events=[
            Event(
                id="d1",
                type=EventType.SUPPLIER_DISRUPTION,
                description="Port strike",
                impact_product_id="widget_a",
                duration=3,
                extra_lead_time=4,
            )
        ],
        balance=500.0,
        warehouse_capacity=100.0,
    )
    env = WarehouseEnv(initial_state=disrupted_state, max_steps=15)
    env.reset()
    obs, _, _, _ = env.step(Action(action_type=ActionType.REORDER_STOCK, product_id="widget_a", quantity=1))
    # Normal widget_a lead time (3) + extra_lead_time (4) = 7
    assert obs.upcoming_deliveries[0].arrival_day == 7
    assert obs.upcoming_deliveries[0].delayed_days == 4

    # Stochastic mode reproducibility under fixed seed
    stoch_state = State(
        warehouses={"north": {"widget_a": 4}, "south": {"widget_a": 2}},
        warehouse_capacities={"north": 100.0, "south": 100.0},
        pending_orders=[],
        balance=1000.0,
        stochastic_mode=True,
        disruption_prob=0.5,
        demand_arrival_prob=1.0,
        seed=123,
    )
    env1 = WarehouseEnv(initial_state=stoch_state, max_steps=10, seed=123)
    env2 = WarehouseEnv(initial_state=stoch_state, max_steps=10, seed=123)
    env1.reset()
    env2.reset()

    for _ in range(5):
        o1, r1, _, _ = env1.step(Action(action_type=ActionType.WAIT))
        o2, r2, _, _ = env2.step(Action(action_type=ActionType.WAIT))
        assert r1 == r2
        assert [o.id for o in o1.pending_orders] == [o.id for o in o2.pending_orders]
    assert env1.state().total_orders_seen >= 5


def test_warehouse_incident_reduces_effective_capacity():
    state = State(
        inventory={"widget_b": 4},  # 20 cu
        pending_orders=[Order(id="o1", product_id="widget_b", quantity=1, price_per_unit=100.0, deadline=10)],
        active_events=[
            Event(
                id="inc1",
                type=EventType.WAREHOUSE_INCIDENT,
                description="Maintenance",
                multiplier=0.5,
                duration=2,
            )
        ],
        balance=500.0,
        warehouse_capacity=30.0,  # Effective cap = 15 cu during incident -> 5 cu over!
    )
    env = WarehouseEnv(initial_state=state, max_steps=5)
    env.reset()
    _, _, _, info = env.step(Action(action_type=ActionType.WAIT))
    assert info["over_capacity_penalty"] == pytest.approx(25.0, abs=1e-4)
