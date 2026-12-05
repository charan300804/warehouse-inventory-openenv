from typing import Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from environment import WarehouseEnv
from models import Action, Observation, Task
from tasks import WarehouseGrader, create_tasks

app = FastAPI(
    title="Warehouse Inventory Management OpenEnv",
    description=(
        "A production-grade OpenEnv environment for training and evaluating AI agents "
        "in a real-world warehouse logistics simulation. "
        "Use /reset to start a task, /step to act, /state to inspect, and /grader to score."
    ),
    version="1.0.0",
)

# Allow cross-origin requests so browsers (Swagger UI, frontends) can call the API freely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Singleton environment state (sufficient for single-agent demos) ---
_env: Optional[WarehouseEnv] = None
_current_task: Optional[Task] = None
tasks = create_tasks()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", summary="Health check and welcome message")
def root():
    """Returns a welcome message and links to key endpoints."""
    return {
        "message": "Welcome to Warehouse Inventory Management OpenEnv",
        "documentation": "/docs",
        "tasks": "/tasks",
        "status": "Ready",
    }


@app.get("/tasks", summary="List all available tasks")
def list_tasks():
    """
    Returns all available tasks with their metadata, plus the action and observation
    JSON schemas so agents know exactly what to send and expect.
    """
    return {
        "tasks": [t.model_dump() for t in tasks],
        "action_schema": Action.model_json_schema(),
        "observation_schema": Observation.model_json_schema(),
    }


@app.post("/reset", summary="Reset the environment for a specific task", response_model=Observation)
def reset(task_id: str, seed: Optional[int] = None):
    """
    Initialise (or re-initialise) the environment for the given task_id.
    Returns the initial observation.

    Args:
        task_id: One of task_1 | task_2 | task_3 | task_4 | task_5 | task_6
        seed: Optional RNG seed for stochastic episodes.
    """
    global _env, _current_task

    task = next((t for t in tasks if t.id == task_id), None)
    if not task:
        valid_ids = [t.id for t in tasks]
        raise HTTPException(
            status_code=404,
            detail=f"Task '{task_id}' not found. Valid task IDs: {valid_ids}",
        )

    _current_task = task
    _env = WarehouseEnv(initial_state=task.initial_state, max_steps=task.max_steps, seed=seed)
    obs = _env.reset()
    return obs


@app.post("/step", summary="Submit one agent action and advance the environment")
def step(action: Action = Body(...)):
    """
    Process the agent's action and return the next observation, reward, done flag,
    and diagnostic info.

    The request body must be a JSON object with an `action_type` field:
    - `{"action_type": "fulfill_order", "order_id": "<id>"}`
    - `{"action_type": "reorder_stock", "product_id": "<id>", "quantity": <int>, "warehouse_id": "<optional>"}`
    - `{"action_type": "transfer_stock", "product_id": "<id>", "quantity": <int>, "warehouse_id": "<src>", "target_warehouse_id": "<dst>"}`
    - `{"action_type": "wait"}`
    """
    if _env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment has not been reset. Call POST /reset?task_id=<id> first.",
        )

    obs, reward, done, info = _env.step(action)
    return {
        "observation": obs,
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state", summary="Inspect the full internal state of the environment")
def get_state():
    """
    Returns the complete internal State object, including the action history log.
    Useful for debugging and post-episode analysis.
    """
    if _env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment has not been reset. Call POST /reset?task_id=<id> first.",
        )
    return _env.state()


@app.get("/grader", summary="Score the current episode against the task target")
def grader():
    """
    Evaluates the agent's performance on the current task.

    Score formula:
        score = 0.7 * (total_profit / target_profit) + 0.3 * fulfillment_rate

    Score range: 0.0 (worst) to 1.0 (best).
    """
    if _env is None or _current_task is None:
        raise HTTPException(
            status_code=400,
            detail="Environment has not been reset. Call POST /reset?task_id=<id> first.",
        )

    current_state = _env.state()
    score = WarehouseGrader.grade(_current_task, current_state)
    total_orders = max(len(_current_task.initial_state.pending_orders), current_state.total_orders_seen)
    fulfilled_orders = (
        current_state.fulfilled_orders_count
        if (current_state.fulfilled_orders_count > 0 or current_state.expired_orders_count > 0)
        else total_orders - len(current_state.pending_orders)
    )
    return {
        "score": score,
        "task_id": _current_task.id,
        "task_name": _current_task.name,
        "total_profit": current_state.total_profit,
        "target_profit": _current_task.target_profit,
        "fulfillment_details": {
            "total_orders": total_orders,
            "remaining_orders": len(current_state.pending_orders),
            "fulfilled_orders": fulfilled_orders,
            "expired_orders": current_state.expired_orders_count,
        },
    }


@app.post("/baseline", summary="Run the GPT-4o baseline agent against all tasks")
async def run_baseline():
    """
    Triggers the baseline agent (baseline.py) as a subprocess.
    Requires the OPENAI_API_KEY environment variable to be set.

    NOTE: This runs synchronously in a thread pool to avoid blocking the event loop.
    Results are printed to the server log.
    """
    import asyncio
    import os
    import sys

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="OPENAI_API_KEY environment variable is not set. Cannot run baseline.",
        )

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "baseline.py",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()

        output = stdout.decode(errors="replace")
        errors = stderr.decode(errors="replace")

        if proc.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Baseline agent failed.",
                    "stderr": errors[:2000],
                    "stdout": output[:2000],
                },
            )

        return {
            "message": "Baseline agent completed successfully.",
            "output": output,
            "return_code": proc.returncode,
        }
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="baseline.py not found in the working directory.",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
