I wrote one Python file, `langgraph_streaming_modes.py`, with an industry example for each of the 7 modes plus one that combines modes. I ran it against LangGraph 1.3.5 and every demo works. You don't need an API key: the chatbot uses a fake LLM, and you can swap in `ChatOpenAI` or `ChatAnthropic` without changing anything else.

```bash
pip install -U langgraph langchain-core
python langgraph_streaming_modes.py          # all demos
python langgraph_streaming_modes.py tasks    # just one
```

Every call passes `version="v2"`, so each streamed item is a typed part: `{"type": mode, "ns": ..., "data": ...}`. These match the `ValuesStreamPart`, `UpdatesStreamPart` and other types in the docs you pasted.

## Which mode to use when

| Mode | Example in the file | Use it when… |
|---|---|---|
| **values** | Banking loan underwriting dashboard | The UI redraws the whole state each step, like a form or record card. It's simple, but you get the full state every time. |
| **updates** | E-commerce order tracker | You only care what changed and which node changed it: progress lines like "Payment captured → Packed → Shipped". This is the usual default for agents. |
| **messages** | Telecom support chatbot | You want ChatGPT-style typing. You get `(token, metadata)`; filter on `metadata["langgraph_node"]` so tokens from internal LLM calls don't leak to the user. |
| **custom** | Insurance claim OCR progress bar | A node runs a long time and you want to report progress from inside it. Call `get_stream_writer()` and send anything, such as "page 3/5" or tool status. |
| **checkpoints** | Legal contract review audit log | You need durability: an audit trail, resume after a crash, or time-travel and replay. Requires a checkpointer. |
| **tasks** | Manufacturing quotes from 3 suppliers in parallel | You fan out work with `Send` and want to watch each task start and finish, with its result or error. Requires a checkpointer. |
| **debug** | Fintech fraud pipeline troubleshooting | You're in development and something is wrong. It gives checkpoints, tasks and step metadata together, so it's noisy; don't use it in production. |

## How to choose in practice

- **Chat apps:** use `["messages", "updates"]`, with tokens for the chat bubble and updates for the "agent is searching…" line.
- **Long batch or pipeline jobs:** use `["updates", "custom"]`, with step results plus live progress. The `combined` demo shows this.
- **Dashboards over a single record:** use `values`.
- **Compliance, resumability or human-in-the-loop:** use `checkpoints`, with a real checkpointer such as Postgres instead of `InMemorySaver`.
- **Parallel fan-out monitoring:** use `tasks`.
- **"Why did my graph do that?":** use `debug`, then switch it off.

**Watch out for:**
- `checkpoints`, `tasks` and `debug` give you nothing without `compile(checkpointer=...)` and a `thread_id` in the config.
- Event order isn't fixed. In the combined run, all the `custom` events arrived before the node's `updates` event, because `updates` is sent only when the node returns.
- Parallel tasks can finish in any order. In the run, the suppliers finished in the reverse of the order they started.