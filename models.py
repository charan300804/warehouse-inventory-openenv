from enum import Enum
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    FULFILL_ORDER = "fulfill_order"
    REORDER_STOCK = "reorder_stock"
    WAIT = "wait"


class Product(BaseModel):
    id: str
    name: str
    base_cost: float
    sale_price: float
    weight: float
    volume: float  # cubic units
    lead_time: int  # Days for delivery


class Order(BaseModel):
    id: str
    product_id: str
    quantity: int
    price_per_unit: float
    deadline: int
    priority: int = 1


class Delivery(BaseModel):
    product_id: str
    quantity: int
    arrival_day: int
    cost: float


class EventType(str, Enum):
    DEMAND_SPIKE = "demand_spike"
    DELIVERY_DELAY = "delivery_delay"
    WAREHOUSE_INCIDENT = "warehouse_incident"


class Event(BaseModel):
    id: str
    type: EventType
    description: str
    impact_product_id: Optional[str] = None
    multiplier: float = 1.0
    duration: int = 1


class Action(BaseModel):
    action_type: ActionType
    order_id: Optional[str] = None
    product_id: Optional[str] = None
    quantity: Optional[int] = None


class State(BaseModel):
    day: int = 0
    inventory: Dict[str, int] = {}
    pending_orders: List[Order] = []
    upcoming_deliveries: List[Delivery] = []
    active_events: List[Event] = []
    balance: float = 1000.0
    warehouse_capacity: float = 1000.0  # Volumetric (cubic units)
    total_profit: float = 0.0
    total_revenue: float = 0.0   # Gross revenue (new field for clarity)
    total_cost: float = 0.0      # Total costs incurred (new field for clarity)
    status: str = "RUNNING"
    history: List[str] = []      # Action/event log for debugging


class Observation(BaseModel):
    day: int
    inventory: Dict[str, int]
    pending_orders: List[Order]
    upcoming_deliveries: List[Delivery]
    active_events: List[Event]
    balance: float
    warehouse_capacity: float
    current_occupancy: float
    message: str = ""


class Reward(BaseModel):
    value: float
    reason: str
    breakdown: Dict[str, float] = {}


class Task(BaseModel):
    id: str
    name: str
    description: str
    difficulty: str
    max_steps: int
    initial_state: State
    target_profit: float
