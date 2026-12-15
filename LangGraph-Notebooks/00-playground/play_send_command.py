
import operator
from typing import Annotated
from typing_extensions import TypedDict, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, Command


# 1. Overall graph state
class TradeState(TypedDict):
    trades: list[dict]

    check_results: Annotated[
        list[dict], operator.add
    ]

    failed_trades: list[dict]
    overall_status: str


# 2. Worker-specific input
class TradeWorkerInput(TypedDict):
    trade: dict


# 3. Fan-out: dynamically dispatch trades
def dispatch_trades(state: TradeState):

    return [
        Send("validate_trade", {"trade": trade})
        for trade in state["trades"]
    ]


# 4. Individual trade validation worker
# Add this node
def dispatch(state: TradeState):
    return {}



# Correct graph wiring:
builder = StateGraph(TradeState)

builder.add_node("dispatch", dispatch)
builder.add_node("validate_trade", validate_trade)
builder.add_node("decide_next_step", decide_next_step)
builder.add_node("matched", matched)
builder.add_node("exception_handler", exception_handler)

builder.add_edge(START, "dispatch")

builder.add_conditional_edges(
    "dispatch",
    dispatch_trades,
    ["validate_trade"]
)

# Wait for all dynamically dispatched worker tasks
builder.add_edge("validate_trade", "decide_next_step")

# Command controls the next step
builder.add_edge("matched", END)
builder.add_edge("exception_handler", END)

graph = builder.compile()


# This design needs a separate dispatch node.
# See the corrected graph structure below.


initial_state = {
    "trades": [
        {
            "trade_id": "T101",
            "counterparty": "BANK_A"
        },
        {
            "trade_id": "T102",
            "counterparty": "BANK_B"
        },
        {
            "trade_id": "T103",
            "counterparty": "BANK_C"
        }
    ],
    "check_results": [],
    "failed_trades": [],
    "overall_status": ""
}

result = graph.invoke(initial_state)

print(result)

print("debug")
