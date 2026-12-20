"""
LangGraph streaming: one industry example per stream mode.

Runs with no API key: the LLM in the `messages` demo is a fake chat model.
Swap it for a real one (e.g. ChatOpenAI / ChatAnthropic) and nothing else changes.

    pip install -U langgraph langchain-core
    python langgraph_streaming_modes.py            # run every demo
    python langgraph_streaming_modes.py messages   # run one demo

Uses `version="v2"`, so every streamed item is a typed dict:
    {"type": <mode>, "ns": <subgraph namespace>, "data": <payload>, ...}
"""

import operator
import sys
import time
from typing import Annotated, TypedDict

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send


def header(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


# ----------------------------------------------------------------------------
# 1. values — BANKING: loan underwriting dashboard
#    The UI re-renders the WHOLE application card after every step.
# ----------------------------------------------------------------------------
class LoanState(TypedDict, total=False):
    applicant: str
    amount: int
    credit_score: int
    debt_to_income: float
    decision: str


def pull_credit(s: LoanState):
    return {"credit_score": 742}


def compute_dti(s: LoanState):
    return {"debt_to_income": 0.31}


def decide(s: LoanState):
    ok = s["credit_score"] > 700 and s["debt_to_income"] < 0.4
    return {"decision": "APPROVED" if ok else "MANUAL_REVIEW"}


loan_graph = (
    StateGraph(LoanState)
    .add_node(pull_credit).add_node(compute_dti).add_node(decide)
    .add_edge(START, "pull_credit").add_edge("pull_credit", "compute_dti")
    .add_edge("compute_dti", "decide").add_edge("decide", END)
    .compile()
)


def demo_values():
    header("values  |  Banking: loan underwriting dashboard (full state each step)")
    for part in loan_graph.stream(
        {"applicant": "A. Rao", "amount": 500_000}, stream_mode="values", version="v2"
    ):
        print("dashboard snapshot ->", part["data"])


# ----------------------------------------------------------------------------
# 2. updates — E-COMMERCE: order fulfilment tracker
#    Only the delta from each node: "Payment captured", "Shipped", ...
# ----------------------------------------------------------------------------
class OrderState(TypedDict, total=False):
    order_id: str
    payment: str
    warehouse: str
    tracking: str


order_graph = (
    StateGraph(OrderState)
    .add_node("capture_payment", lambda s: {"payment": "captured"})
    .add_node("pick_and_pack", lambda s: {"warehouse": "BLR-02 packed"})
    .add_node("ship", lambda s: {"tracking": "DLV123456IN"})
    .add_edge(START, "capture_payment").add_edge("capture_payment", "pick_and_pack")
    .add_edge("pick_and_pack", "ship").add_edge("ship", END)
    .compile()
)


def demo_updates():
    header("updates  |  E-commerce: order tracker (only what each node changed)")
    for part in order_graph.stream({"order_id": "ORD-9001"}, stream_mode="updates", version="v2"):
        for node, delta in part["data"].items():
            print(f"[{node}] -> {delta}")


# ----------------------------------------------------------------------------
# 3. messages — TELECOM: customer-support chatbot, token-by-token typing effect
# ----------------------------------------------------------------------------
class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


support_llm = GenericFakeChatModel(
    messages=iter([AIMessage(
        content="Your 5G plan renews on 1 Jan. I've added 10 GB free data for the outage."
    )])
)  # replace with a real chat model in production


def support_agent(s: ChatState):
    return {"messages": [support_llm.invoke(s["messages"])]}


chat_graph = (
    StateGraph(ChatState).add_node(support_agent)
    .add_edge(START, "support_agent").add_edge("support_agent", END).compile()
)


def demo_messages():
    header("messages  |  Telecom: support chatbot (stream LLM tokens)")
    print("bot: ", end="", flush=True)
    for part in chat_graph.stream(
        {"messages": [HumanMessage("My data stopped working, help?")]},
        stream_mode="messages", version="v2",
    ):
        token, meta = part["data"]
        if meta["langgraph_node"] == "support_agent":  # filter by node
            print(token.content, end="", flush=True)
    print()


# ----------------------------------------------------------------------------
# 4. custom — INSURANCE: claim document processing with a progress bar
#    Emit your own events from inside a long-running node.
# ----------------------------------------------------------------------------
class ClaimState(TypedDict, total=False):
    claim_id: str
    pages: int
    extracted_fields: int


def ocr_claim_docs(s: ClaimState):
    writer = get_stream_writer()
    for page in range(1, s["pages"] + 1):
        time.sleep(0.05)  # pretend OCR
        writer({"stage": "ocr", "page": page, "of": s["pages"]})
    writer({"stage": "ocr", "status": "done"})
    return {"extracted_fields": 27}


claim_graph = (
    StateGraph(ClaimState).add_node(ocr_claim_docs)
    .add_edge(START, "ocr_claim_docs").add_edge("ocr_claim_docs", END).compile()
)


def demo_custom():
    header("custom  |  Insurance: claim OCR progress events from inside a node")
    for part in claim_graph.stream(
        {"claim_id": "CLM-77", "pages": 5}, stream_mode="custom", version="v2"
    ):
        ev = part["data"]
        if "page" in ev:
            bar = "#" * ev["page"] + "-" * (ev["of"] - ev["page"])
            print(f"OCR [{bar}] {ev['page']}/{ev['of']}")
        else:
            print("OCR complete")


# ----------------------------------------------------------------------------
# 5. checkpoints — LEGAL: contract review with an audit trail / resumability
#    Each saved checkpoint is pushed to you (same shape as get_state()).
# ----------------------------------------------------------------------------
class ContractState(TypedDict, total=False):
    contract: str
    clauses_flagged: list[str]
    risk: str


contract_graph = (
    StateGraph(ContractState)
    .add_node("flag_clauses", lambda s: {"clauses_flagged": ["indemnity", "auto-renewal"]})
    .add_node("score_risk", lambda s: {"risk": "medium"})
    .add_edge(START, "flag_clauses").add_edge("flag_clauses", "score_risk")
    .add_edge("score_risk", END)
    .compile(checkpointer=InMemorySaver())  # REQUIRED for checkpoints
)


def demo_checkpoints():
    header("checkpoints  |  Legal: contract review audit log (needs checkpointer)")
    cfg = {"configurable": {"thread_id": "contract-acme-2026"}}
    for part in contract_graph.stream(
        {"contract": "MSA_Acme.pdf"}, cfg, stream_mode="checkpoints", version="v2"
    ):
        cp = part["data"]
        cp_id = cp["config"]["configurable"]["checkpoint_id"]
        print(f"saved {cp_id[:13]}...  step={cp['metadata']['step']:>2}  "
              f"next={cp['next']}  values={cp['values']}")


# ----------------------------------------------------------------------------
# 6. tasks — MANUFACTURING PROCUREMENT: parallel supplier quotes
#    See each task start/finish, its result, and which one failed.
# ----------------------------------------------------------------------------
class RFQState(TypedDict, total=False):
    part_no: str
    suppliers: list[str]
    quotes: Annotated[list[dict], operator.add]


def fan_out(s: RFQState):
    return [Send("get_quote", {"supplier": sup, "part_no": s["part_no"]}) for sup in s["suppliers"]]


def get_quote(s: dict):
    prices = {"Tata Steel": 812.0, "JSW": 799.5, "Hindalco": 830.0}
    return {"quotes": [{"supplier": s["supplier"], "price": prices[s["supplier"]]}]}


rfq_graph = (
    StateGraph(RFQState).add_node(get_quote)
    .add_conditional_edges(START, fan_out, ["get_quote"])
    .add_edge("get_quote", END)
    .compile(checkpointer=InMemorySaver())  # REQUIRED for tasks
)


def demo_tasks():
    header("tasks  |  Procurement: parallel supplier quotes (needs checkpointer)")
    cfg = {"configurable": {"thread_id": "rfq-bolt-m12"}}
    for part in rfq_graph.stream(
        {"part_no": "M12-BOLT", "suppliers": ["Tata Steel", "JSW", "Hindalco"]},
        cfg, stream_mode="tasks", version="v2",
    ):
        t = part["data"]
        if "input" in t:   # task started
            print(f"START  {t['name']:<9} id={t['id'][:8]} input={t['input']}")
        else:              # task finished
            status = f"ERROR {t['error']}" if t.get("error") else f"result={t['result']}"
            print(f"FINISH {t['name']:<9} id={t['id'][:8]} {status}")


# ----------------------------------------------------------------------------
# 7. debug — FINTECH: troubleshooting a fraud-scoring pipeline in development
#    Everything: checkpoints + tasks + step/timestamp metadata.
# ----------------------------------------------------------------------------
class TxnState(TypedDict, total=False):
    txn_id: str
    amount: int
    velocity_flag: bool
    fraud_score: float


fraud_graph = (
    StateGraph(TxnState)
    .add_node("velocity_check", lambda s: {"velocity_flag": s["amount"] > 100_000})
    .add_node("score", lambda s: {"fraud_score": 0.91 if s["velocity_flag"] else 0.05})
    .add_edge(START, "velocity_check").add_edge("velocity_check", "score")
    .add_edge("score", END)
    .compile(checkpointer=InMemorySaver())
)


def demo_debug():
    header("debug  |  Fintech: fraud pipeline troubleshooting (everything)")
    cfg = {"configurable": {"thread_id": "txn-debug-1"}}
    for part in fraud_graph.stream(
        {"txn_id": "TXN-42", "amount": 250_000}, cfg, stream_mode="debug", version="v2"
    ):
        ev = part["data"]
        p = ev["payload"]
        detail = p.get("name") or p.get("next")
        print(f"step={ev['step']:>2}  {ev['type']:<11} {detail}")


# ----------------------------------------------------------------------------
# BONUS — combine modes (the common production setup)
#    e.g. a chat UI uses ["messages", "updates"]: tokens for the bubble and
#    updates for the "agent is doing X" line. Here: ["updates", "custom"].
# ----------------------------------------------------------------------------
def demo_combined():
    header("combined  |  ['updates', 'custom']: claim progress + node results together")
    for part in claim_graph.stream(
        {"claim_id": "CLM-78", "pages": 3}, stream_mode=["updates", "custom"], version="v2"
    ):
        print(f"{part['type']:<8} {part['data']}")


DEMOS = {
    "values": demo_values, "updates": demo_updates, "messages": demo_messages,
    "custom": demo_custom, "checkpoints": demo_checkpoints, "tasks": demo_tasks,
    "debug": demo_debug, "combined": demo_combined,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or DEMOS:
        DEMOS[name]()