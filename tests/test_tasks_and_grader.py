from models import State
from tasks import WarehouseGrader, create_tasks


def test_all_six_tasks_exist_and_have_valid_config():
    tasks = create_tasks()
    ids = [t.id for t in tasks]
    assert ids == ["task_1", "task_2", "task_3", "task_4", "task_5", "task_6"]
    for task in tasks:
        assert task.max_steps > 0
        assert task.target_profit > 0


def test_grader_bounds_and_dynamic_order_count():
    tasks = {t.id: t for t in create_tasks()}
    t1 = tasks["task_1"]

    # Perfect score
    perfect = State(pending_orders=[], total_profit=t1.target_profit * 2, fulfilled_orders_count=3, total_orders_seen=3)
    assert WarehouseGrader.grade(t1, perfect) == 1.0

    # Zero profit, zero fulfilled
    terrible = State(
        pending_orders=list(t1.initial_state.pending_orders),
        total_profit=-500.0,
        fulfilled_orders_count=0,
        total_orders_seen=3,
    )
    assert WarehouseGrader.grade(t1, terrible) == 0.0

    # Stochastic task with extra dynamically arrived orders
    t6 = tasks["task_6"]
    stoch_final = State(
        pending_orders=[],
        total_profit=t6.target_profit,
        fulfilled_orders_count=5,
        expired_orders_count=5,
        total_orders_seen=10,
    )
    # 0.7 * 1.0 + 0.3 * (5/10) = 0.85
    assert WarehouseGrader.grade(t6, stoch_final) == 0.85
