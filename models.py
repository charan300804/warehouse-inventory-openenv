from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    FULFILL_ORDER = "fulfill_order"
    REORDER_STOCK = "reorder_stock"
    TRANSFER_STOCK = "transfer_stock"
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
    warehouse_id: Optional[str] = None


class Delivery(BaseModel):
    product_id: str
    quantity: int
    arrival_day: int
    cost: float
    warehouse_id: str = "main"
    delayed_days: int = 0


class EventType(str, Enum):
    DEMAND_SPIKE = "demand_spike"
    DELIVERY_DELAY = "delivery_delay"
    WAREHOUSE_INCIDENT = "warehouse_incident"
    SUPPLIER_DISRUPTION = "supplier_disruption"


class Event(BaseModel):
    id: str
    type: EventType
    description: str
    impact_product_id: Optional[str] = None
    multiplier: float = 1.0
    duration: int = 1
    affected_warehouse_id: Optional[str] = None
    extra_lead_time: int = 0


class Action(BaseModel):
    action_type: ActionType
    order_id: Optional[str] = None
    product_id: Optional[str] = None
    quantity: Optional[int] = None
    warehouse_id: Optional[str] = None
    target_warehouse_id: Optional[str] = None


class State(BaseModel):
    day: int = 0
    inventory: Dict[str, int] = Field(default_factory=dict)
    warehouses: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    warehouse_capacities: Dict[str, float] = Field(default_factory=dict)
    pending_orders: List[Order] = Field(default_factory=list)
    upcoming_deliveries: List[Delivery] = Field(default_factory=list)
    active_events: List[Event] = Field(default_factory=list)
    balance: float = 1000.0
    warehouse_capacity: float = 1000.0  # Volumetric (cubic units)
    total_profit: float = 0.0
    total_revenue: float = 0.0   # Gross revenue
    total_cost: float = 0.0      # Total costs incurred
    over_capacity_penalties: float = 0.0
    expired_order_penalties: float = 0.0
    storage_costs: float = 0.0
    reorder_costs: float = 0.0
    fulfilled_orders_count: int = 0
    expired_orders_count: int = 0
    total_orders_seen: int = 0
    stochastic_mode: bool = False
    disruption_prob: float = 0.0
    demand_arrival_prob: float = 0.0
    seed: Optional[int] = None
    status: str = "RUNNING"
    history: List[str] = Field(default_factory=list)      # Action/event log for debugging
    step_snapshots: List[Dict[str, Any]] = Field(default_factory=list)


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
    warehouses: Dict[str, Dict[str, int]] = Field(default_factory=dict)
    warehouse_capacities: Dict[str, float] = Field(default_factory=dict)
    warehouse_occupancies: Dict[str, float] = Field(default_factory=dict)
    total_profit: float = 0.0
    over_capacity_penalties: float = 0.0
    fulfilled_orders_count: int = 0
    expired_orders_count: int = 0


class Reward(BaseModel):
    value: float
    reason: str
    breakdown: Dict[str, float] = Field(default_factory=dict)


class Task(BaseModel):
    id: str
    name: str
    description: str
    difficulty: str
    max_steps: int
    initial_state: State
    target_profit: float
