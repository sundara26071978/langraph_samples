from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END


class Order(TypedDict):
    steps: list[str]


# A WORKFLOW: the path is written in code, the same every time.
def check(state: Order):
    return {"steps": state["steps"] + ["check"]}

def pack(state: Order):
    return {"steps": state["steps"] + ["pack"]}

def bill(state: Order):
    return {"steps": state["steps"] + ["bill"]}

workflow = StateGraph(Order)
workflow.add_node(check)
workflow.add_node(pack)
workflow.add_node(bill)
workflow.add_edge(START, "check")
workflow.add_edge("check", "pack")
workflow.add_edge("pack", "bill")
workflow.add_edge("bill", END)
workflow = workflow.compile()

print(workflow.invoke({"steps": []}))   # always check -> pack -> bill