from fastapi.testclient import TestClient

import main
from main import app

client = TestClient(app)


def test_root_and_tasks_endpoints():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "Ready"

    r_tasks = client.get("/tasks")
    assert r_tasks.status_code == 200
    data = r_tasks.json()
    assert len(data["tasks"]) == 6
    assert "action_schema" in data
    assert "observation_schema" in data


def test_reset_errors_and_step_before_reset():
    main._env = None
    main._current_task = None

    assert client.post("/step", json={"action_type": "wait"}).status_code == 400
    assert client.get("/state").status_code == 400
    assert client.get("/grader").status_code == 400
    assert client.post("/reset?task_id=nonexistent").status_code == 404


def test_full_task1_episode_via_api():
    obs = client.post("/reset?task_id=task_1").json()
    assert obs["day"] == 0
    assert len(obs["pending_orders"]) == 3

    for order in list(obs["pending_orders"]):
        res = client.post("/step", json={"action_type": "fulfill_order", "order_id": order["id"]})
        assert res.status_code == 200
        payload = res.json()
        obs = payload["observation"]

    assert payload["done"] is True
    grader = client.get("/grader").json()
    assert grader["score"] > 0.95
    assert grader["fulfillment_details"]["fulfilled_orders"] == 3

    state = client.get("/state").json()
    assert len(state["step_snapshots"]) == 4


def test_multi_warehouse_task5_transfer_via_api():
    obs = client.post("/reset?task_id=task_5").json()
    assert "west" in obs["warehouses"]
    assert "east" in obs["warehouses"]

    res = client.post(
        "/step",
        json={
            "action_type": "transfer_stock",
            "product_id": "widget_a",
            "quantity": 4,
            "warehouse_id": "west",
            "target_warehouse_id": "east",
        },
    )
    assert res.status_code == 200
    new_obs = res.json()["observation"]
    assert new_obs["warehouses"]["east"]["widget_a"] == 4
    assert new_obs["warehouses"]["west"]["widget_a"] == 6
