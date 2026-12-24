"""Shared helpers for the long-term memory notebooks (OTC trade prematching).

Three parts:
  1. the domain   - sample trades, compare(), and the controls that memory can never override
  2. the models   - chat model and embeddings (created on first use, so 7.1 needs no API key)
  3. the storage  - open_store() / open_checkpointer() for memory, postgres or mongodb, and recall()

All trades, counterparties and people are made up.
"""

import os
from contextlib import contextmanager
from functools import lru_cache
from urllib.parse import quote, quote_plus

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

# ---------------------------------------------------------------- 1. the domain

FIELDS = ["notional", "currency", "fixed_rate", "effective_date", "maturity_date",
          "day_count", "floating_index", "payment_calendar"]

# Controls live in code, not in memory: nothing an agent learns can widen a tolerance.
TOLERANCE = {"fixed_rate": 0.00001}  # 0.1 basis point

# Only these fields may have learned aliases, and an alias must point at one of these values.
CANONICAL = {
    "day_count": {"ACT/360", "ACT/365F", "30/360"},
    "floating_index": {"SOFR", "ESTR", "SONIA"},
    "payment_calendar": {"USNY", "GBLO", "TARGET"},
}


def make_trade(trade_id: str, counterparty: str, **changes) -> dict:
    """A USD interest rate swap. Pass keyword arguments to change any field."""
    trade = {
        "trade_id": trade_id, "product": "IRS", "counterparty": counterparty,
        "notional": 50_000_000, "currency": "USD", "fixed_rate": 0.0385,
        "effective_date": "2027-01-05", "maturity_date": "2032-01-05",
        "day_count": "ACT/360", "floating_index": "SOFR", "payment_calendar": "USNY",
    }
    return {**trade, **changes}


def compare(ours: dict, theirs: dict, conventions: list[dict] = ()) -> list[dict]:
    """Return the breaks between our booking and the counterparty's version.

    conventions are learned facts such as
    {"field": "day_count", "theirs": "A360", "means": "ACT/360"}.
    """
    aliases = {(c["field"], c["theirs"]): c["means"] for c in conventions
               if validate_convention(c) is None}  # re-check on read: memory is untrusted input
    breaks = []
    for field in FIELDS:
        a, b = ours[field], theirs[field]
        b_normal = aliases.get((field, b), b)
        if field in TOLERANCE:
            same = abs(a - b_normal) <= TOLERANCE[field] + 1e-12
        else:
            same = a == b_normal
        if not same:
            breaks.append({"field": field, "ours": a, "theirs": b})
    return breaks


def validate_convention(c: dict) -> str | None:
    """Return why a convention may NOT be learned, or None if it is acceptable."""
    allowed = CANONICAL.get(c["field"])
    if allowed is None:
        return f"{c['field']} is an economic term: a difference is a real break, never an alias"
    if c["means"] not in allowed:
        return f"{c['means']} is not a known {c['field']}"
    # Look inside the label too: a model may extract "BANKB's 30/360" instead of "30/360".
    label = c["theirs"].upper()
    if label in allowed or any(value in label for value in allowed - {c["means"]}):
        return f"{c['theirs']} already has its own meaning, so it cannot stand for {c['means']}"
    return None


def describe(breaks: list[dict]) -> str:
    return "; ".join(f"{b['field']}: ours={b['ours']} theirs={b['theirs']}" for b in breaks) or "no breaks"


# ---------------------------------------------------------------- 2. the models


@lru_cache
def get_model():
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        os.getenv("PREMATCH_MODEL", "openai/gpt-6-luna-pro"), model_provider="openrouter",
        api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1",
        max_tokens=10_000, temperature=0.0)


@lru_cache
def get_embeddings():
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model="openai/text-embedding-3-small", api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False)  # False = send plain text, not OpenAI token IDs


# ---------------------------------------------------------------- 3. the storage

PG_SCHEMA = "ltm_prematching"  # our own schema, so nothing else in your database is touched
MONGO_DB = "ltm_prematching"


def postgres_uri() -> str:
    env = os.environ
    options = quote(f"-csearch_path={PG_SCHEMA}")
    return (f"postgresql://{quote_plus(env['POSTGRES_USER'])}:{quote_plus(env['POSTGRES_PASSWORD'])}"
            f"@{env['POSTGRES_HOST']}:{env['POSTGRES_PORT']}/{env['POSTGRES_DB']}"
            f"?sslmode=disable&options={options}")


def _create_pg_schema() -> None:
    import psycopg

    with psycopg.connect(postgres_uri(), autocommit=True) as conn:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {PG_SCHEMA}")


@contextmanager
def open_store(backend: str = "memory"):
    """Long-term memory: 'memory', 'postgres' or 'mongodb'. Same interface for all three."""
    if backend == "memory":
        from langgraph.store.memory import InMemoryStore

        yield InMemoryStore()
    elif backend == "postgres":
        from langgraph.store.postgres import PostgresStore

        _create_pg_schema()
        with PostgresStore.from_conn_string(postgres_uri()) as store:
            store.setup()  # creates the tables the first time; safe to repeat
            yield store
    elif backend == "mongodb":
        from langgraph.store.mongodb import MongoDBStore

        with MongoDBStore.from_conn_string(os.environ["MONGODB_ATLAS_URI"], db_name=MONGO_DB,
                                           collection_name="memories") as store:
            yield store
    else:
        raise ValueError(f"unknown backend: {backend}")


@contextmanager
def open_checkpointer(backend: str = "memory"):
    """Short-term memory (one thread). Needed for interrupt(), as in 7.4 and 7.6."""
    if backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
    elif backend == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver

        _create_pg_schema()
        with PostgresSaver.from_conn_string(postgres_uri()) as saver:
            saver.setup()
            yield saver
    elif backend == "mongodb":
        from langgraph.checkpoint.mongodb import MongoDBSaver

        with MongoDBSaver.from_conn_string(os.environ["MONGODB_ATLAS_URI"], db_name=MONGO_DB) as saver:
            yield saver
    else:
        raise ValueError(f"unknown backend: {backend}")


def recall(store, namespace: tuple, query: str, limit: int = 3, filter: dict | None = None):
    """Search by meaning on any backend. Each memory needs a "text" field.

    With a vector index the store ranks the items. Without one, Postgres and InMemoryStore
    silently IGNORE query= (you get unranked items) and MongoDB cannot run it, so we fetch the
    candidates and rank them here. Fine for a few hundred items; use a vector index beyond that.
    """
    if getattr(store, "index_config", None):
        return store.search(namespace, query=query, filter=filter, limit=limit)
    items = store.search(namespace, filter=filter, limit=200)
    if not items:
        return []
    import numpy as np

    embeddings = get_embeddings()
    docs = np.array(embeddings.embed_documents([i.value["text"] for i in items]))
    q = np.array(embeddings.embed_query(query))
    scores = docs @ q / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))
    for item, score in zip(items, scores):
        item.score = float(score)
    return sorted(items, key=lambda i: i.score, reverse=True)[:limit]


def wipe(store, prefix: tuple) -> int:
    """Delete every memory under a namespace prefix (used to make the demos repeatable)."""
    if not prefix:
        raise ValueError("refusing to wipe the whole store: give a namespace prefix")
    count = 0
    while items := store.search(prefix, limit=100):
        for item in items:
            store.delete(item.namespace, item.key)
        count += len(items)
    return count
