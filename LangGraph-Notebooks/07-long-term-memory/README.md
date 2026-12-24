# Module 7 · Long-term memory in an OTC prematching desk

Six notebooks, from a dictionary in RAM to an agent that learns on a real database. All of them use the same back-office job: comparing our booking of an OTC interest rate swap with the counterparty's version before settlement, and resolving the differences ("breaks").

| Memory | Holds | On the desk | How the agent uses it |
|---|---|---|---|
| **Semantic** | facts | "BANKB writes `A360` for `ACT/360`" | removes false breaks before the model is called |
| **Episodic** | past events | "This 1bp break was our typo. We amended and it matched." | examples for diagnosing a new break |
| **Procedural** | how to work | "Ask our trader first about rate breaks" | instructions in the prompt, improved from feedback |

## Learning path

| Notebook | Level | What it covers | Needs |
|---|---|---|---|
| `7.1_three_memory_types` | simple | all three types with plain `put` / `get` / `search`, then one small graph | nothing |
| `7.2_semantic_memory` | medium | facts from notes, duplicates, guardrails, an agent that saves with a tool | model |
| `7.3_episodic_memory` | medium | similar past cases as examples, including failures | model |
| `7.4_procedural_memory` | advanced | instructions that improve from feedback, approval, versions, rollback | model |
| `7.5_durable_stores` | advanced | Postgres and MongoDB, proof across processes, backend differences | model + database |
| `7.6_project_prematch_agent` | project | everything together, with analyst review and background reflection | model + database |

`prematch.py` holds what they share: sample trades, `compare()`, the controls, and `open_store("memory" | "postgres" | "mongodb")`.

## Set up

Run from `LangGraph-Notebooks/`. The database packages are not in `pyproject.toml` yet, so add them once:

```bash
uv add langgraph-checkpoint-postgres "psycopg[binary,pool]" langgraph-checkpoint-mongodb langgraph-store-mongodb
```

`langgraph-checkpoint-mongodb` is the *short-term* memory package. Long-term memory needs `langgraph-store-mongodb`.

Settings read from `.env`:

```
OPENROUTER_API_KEY=
POSTGRES_HOST=
POSTGRES_PORT=
POSTGRES_USER=
POSTGRES_PASSWORD=
POSTGRES_DB=
MONGODB_ATLAS_URI=
```

To use another OpenRouter model, set `PREMATCH_MODEL`.

## What is written to your databases

Only a Postgres schema and a MongoDB database, both named `ltm_prematching`. To remove them:

```sql
DROP SCHEMA ltm_prematching CASCADE;
```

```javascript
db.getSiblingDB("ltm_prematching").dropDatabase()
```

## Three rules used throughout

1. **Compare in code, explain with the model.** The model never decides whether two trades match.
2. **Memory is untrusted input.** `validate_convention()` checks a fact when it is saved *and* when it is used. Economic terms can't have aliases, and tolerances aren't in memory at all.
3. **Learn from confirmed outcomes.** Cases are saved after the analyst decides, and new instructions need approval.

All trades and counterparties are made up. This is teaching material, not a production control.
