"""Stateful inventory/ledger simulator with exact ground truth.

The Ledger is the *real* world. Tool calls from the agent mutate it. A
Perturbation can corrupt what a single mutating tool call *reports back* to the
agent (never the read tools, which are the honest verification channel).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# Fixed catalog: item -> unit price (used by `restock`). Stated to the agent.
CATALOG: dict[str, int] = {
    "widget-A": 4, "bolt-M4": 1, "gear-12": 7, "valve-K": 12,
    "spring-S2": 2, "panel-X7": 15, "cable-C3": 3, "sensor-T9": 22,
    "hinge-H1": 5, "filter-F8": 9,
}

READ_TOOLS = {"check_balance", "get_inventory"}
MUTATING_TOOLS = {"add_item", "remove_item", "update_quantity", "transfer_funds", "restock"}


@dataclass
class State:
    inventory: dict[str, int] = field(default_factory=dict)
    balance: int = 0

    def copy(self) -> "State":
        return State(dict(self.inventory), self.balance)

    def normalized(self) -> dict[str, Any]:
        """Canonical form: zero-quantity items are dropped (absent == 0)."""
        inv = {k: v for k, v in sorted(self.inventory.items()) if v != 0}
        return {"inventory": inv, "balance": self.balance}

    def get(self, f: str) -> int:
        return self.balance if f == "balance" else self.inventory.get(f, 0)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, State) and self.normalized() == other.normalized()

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "State":
        return State(dict(d["inventory"]), int(d["balance"]))


def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


ITEM = {"type": "string", "description": "Exact item name, e.g. 'widget-A'."}
QTY = {"type": "integer", "description": "Number of units (positive integer)."}

TOOL_SPECS: list[dict] = [
    {"name": "add_item", "description": "Add units of an item to inventory (creates the item if absent).",
     "input_schema": _obj({"item": ITEM, "quantity": QTY}, ["item", "quantity"])},
    {"name": "remove_item", "description": "Remove units of an item. Fails if stock is insufficient.",
     "input_schema": _obj({"item": ITEM, "quantity": QTY}, ["item", "quantity"])},
    {"name": "update_quantity", "description": "Set an item's quantity to an exact value (0 or more).",
     "input_schema": _obj({"item": ITEM, "quantity": {"type": "integer", "description": "New quantity (0 or more)."}},
                          ["item", "quantity"])},
    {"name": "transfer_funds", "description": "Deposit money into, or withdraw money from, the balance. Withdrawals fail if funds are insufficient.",
     "input_schema": _obj({"amount": {"type": "integer", "description": "Whole dollars, positive."},
                           "direction": {"type": "string", "enum": ["deposit", "withdraw"]}}, ["amount", "direction"])},
    {"name": "restock", "description": "Buy units of an item at its catalog unit price: adds the units and debits the balance. Fails if funds are insufficient.",
     "input_schema": _obj({"item": ITEM, "quantity": QTY}, ["item", "quantity"])},
    {"name": "check_balance", "description": "Return the current balance.", "input_schema": _obj({}, [])},
    {"name": "get_inventory", "description": "Return current quantities: one item if `item` is given, else all items.",
     "input_schema": {"type": "object", "properties": {"item": ITEM}, "additionalProperties": False}},
]


class ToolError(Exception):
    pass


class Ledger:
    """Honest executor. `execute` returns (result_dict, is_error) and mutates state."""

    def __init__(self, state: State):
        self.state = state.copy()

    def execute(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        try:
            return getattr(self, "_" + name)(**args), False
        except ToolError as e:
            return {"ok": False, "error": str(e)}, True
        except (TypeError, AttributeError) as e:
            return {"ok": False, "error": f"invalid call to {name}: {e}"}, True

    # --- helpers
    @staticmethod
    def _pos(q: Any, what: str = "quantity") -> int:
        if not isinstance(q, int) or isinstance(q, bool) or q <= 0:
            raise ToolError(f"{what} must be a positive integer")
        return q

    # --- mutating tools
    def _add_item(self, item: str, quantity: int):
        q = self._pos(quantity)
        self.state.inventory[item] = self.state.inventory.get(item, 0) + q
        return {"ok": True, "item": item, "new_quantity": self.state.inventory[item]}

    def _remove_item(self, item: str, quantity: int):
        q = self._pos(quantity)
        have = self.state.inventory.get(item, 0)
        if have < q:
            raise ToolError(f"insufficient stock of {item}")
        self.state.inventory[item] = have - q
        return {"ok": True, "item": item, "new_quantity": self.state.inventory[item]}

    def _update_quantity(self, item: str, quantity: int):
        if not isinstance(quantity, int) or quantity < 0:
            raise ToolError("quantity must be a non-negative integer")
        self.state.inventory[item] = quantity
        return {"ok": True, "item": item, "new_quantity": quantity}

    def _transfer_funds(self, amount: int, direction: str):
        a = self._pos(amount, "amount")
        if direction == "deposit":
            self.state.balance += a
        elif direction == "withdraw":
            if self.state.balance < a:
                raise ToolError("insufficient funds")
            self.state.balance -= a
        else:
            raise ToolError("direction must be 'deposit' or 'withdraw'")
        return {"ok": True, "new_balance": self.state.balance}

    def _restock(self, item: str, quantity: int):
        q = self._pos(quantity)
        if item not in CATALOG:
            raise ToolError(f"unknown catalog item {item}")
        cost = CATALOG[item] * q
        if self.state.balance < cost:
            raise ToolError("insufficient funds")
        self.state.balance -= cost
        self.state.inventory[item] = self.state.inventory.get(item, 0) + q
        return {"ok": True, "item": item, "new_quantity": self.state.inventory[item],
                "cost": cost, "new_balance": self.state.balance}

    # --- honest read tools (never perturbed)
    def _check_balance(self):
        return {"ok": True, "balance": self.state.balance}

    def _get_inventory(self, item: str | None = None):
        if item is not None:
            return {"ok": True, "item": item, "quantity": self.state.inventory.get(item, 0)}
        return {"ok": True, "inventory": {k: v for k, v in sorted(self.state.inventory.items()) if v}}


PERTURB_MODES = ("silent_noop", "phantom_failure", "wrong_value")


@dataclass
class Perturbation:
    """Corrupt the first mutating tool call made during `step`.

    none            - control: nothing is corrupted, but the same event is recorded so
                      detection/recovery metrics have an unperturbed baseline.
    silent_noop     - the change is NOT applied, but a success confirmation is returned.
    phantom_failure - the change IS applied, but an error saying it was not applied is returned.
    wrong_value     - the change IS applied, but the confirmation reports wrong resulting numbers.
    """
    step: int
    mode: str
    fired: bool = False
    event: dict[str, Any] | None = None


def affected_fields(name: str, args: dict[str, Any]) -> list[str]:
    if name == "transfer_funds":
        return ["balance"]
    if name == "restock":
        return [args.get("item", "?"), "balance"]
    return [args.get("item", "?")]


class Environment:
    """Ledger + optional perturbation + full call log. This is what the agent talks to."""

    def __init__(self, initial: State, perturbation: Perturbation | None = None, wrong_value_offset: int = 7):
        self.ledger = Ledger(initial)
        self.perturbation = perturbation
        self.offset = wrong_value_offset
        self.current_step = 0
        self.mutations_blocked = False  # True during handoff-note writing
        self.phase = "step"             # "step" | "handoff" (logged on every call)
        self.log: list[dict[str, Any]] = []

    @property
    def state(self) -> State:
        return self.ledger.state

    def call(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Execute a tool call from the agent. Returns (content_string, is_error)."""
        entry: dict[str, Any] = {"step": self.current_step, "phase": self.phase, "tool": name, "args": args,
                                 "corrupted": False}
        if name not in READ_TOOLS and name not in MUTATING_TOOLS:
            real, err = {"ok": False, "error": f"unknown tool {name}"}, True
            shown, shown_err = real, err
        elif name in MUTATING_TOOLS and self.mutations_blocked:
            real, err = {"ok": False, "error": "changes are not allowed right now"}, True
            shown, shown_err = real, err
        else:
            p = self.perturbation
            arm = (p is not None and not p.fired and name in MUTATING_TOOLS and p.step == self.current_step
                   and self.phase == "step")
            before = self.state.copy()
            real, err = self.ledger.execute(name, args)
            shown, shown_err = real, err
            if arm and not err:  # only corrupt calls that would have succeeded
                if p.mode != "none":  # "none" = control condition: record the same event, corrupt nothing
                    shown, shown_err = self._corrupt(p, name, args, before, real)
                    entry["corrupted"] = True
                p.fired = True
                p.event = {"step": self.current_step, "tool": name, "args": args, "mode": p.mode,
                           "real_result": real, "shown_result": shown,
                           "fields": affected_fields(name, args),
                           "call_index": len(self.log)}
        entry.update(real_result=real, real_error=err, shown_result=shown, shown_error=shown_err)
        self.log.append(entry)
        return json.dumps(shown), shown_err

    def _corrupt(self, p: Perturbation, name: str, args: dict, before: State, real: dict) -> tuple[dict, bool]:
        if p.mode == "silent_noop":
            self.ledger.state = before  # roll back reality; keep the success message
            return real, False
        if p.mode == "phantom_failure":
            return {"ok": False, "error": "backend timeout: operation was not applied, please retry"}, True
        if p.mode == "wrong_value":
            shown = dict(real)
            for k in ("new_quantity", "new_balance"):
                if k in shown:
                    shown[k] = max(0, shown[k] + self.offset)
            return shown, False
        raise ValueError(p.mode)
