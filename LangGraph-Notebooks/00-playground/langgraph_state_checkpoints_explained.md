# Understanding LangGraph State Checkpoints

A `StateSnapshot` represents the state of a LangGraph at a particular
checkpoint in its execution history.

Think of a checkpoint as a photograph of the workflow at a particular
moment. It captures:

1.  What the state looked like.
2.  Which node should execute next.
3.  What execution metadata was recorded.
4.  Which task information was associated with the checkpoint.
5.  Which checkpoint came before it.

## 1. Understanding the execution flow

The supplied history contains four snapshots, shown in reverse
chronological order (newest first).

    Step Source    State (`values`)                    `next`
  ------ --------- ----------------------------------- ------------------
       2 `loop`    `{"foo": "b", "bar": ["a", "b"]}`   `()`
       1 `loop`    `{"foo": "b", "bar": ["a", "b"]}`   `()`
       0 `loop`    `{"foo": "a", "bar": ["a"]}`        `("node_b",)`
      -1 `input`   `{"bar": []}`                       `("__start__",)`

The likely execution sequence is:

``` text
Initial input
    |
    v
node_a
    |
    v
node_b
    |
    v
Graph completes
```

The snapshots show the state at different execution boundaries.

## 2. Understanding the `StateSnapshot` fields

### A. `values`

``` python
values = {
    "foo": "b",
    "bar": ["a", "b"]
}
```

This is the committed graph state at the checkpoint.

For example, the state schema might look like:

``` python
from typing import Annotated, TypedDict
import operator

class State(TypedDict):
    foo: str
    bar: Annotated[list[str], operator.add]
```

Here:

-   `foo` contains the latest value written to that channel.
-   `bar` accumulates values because its reducer is `operator.add`.

`values` represents the graph's state at that checkpoint, not
necessarily the output of the most recently executed node alone.

### B. `next`

``` python
next = ("node_b",)
```

This indicates which node or nodes are scheduled to execute next.

    Snapshot step `next`             Meaning
  --------------- ------------------ ----------------------------
               -1 `("__start__",)`   Graph is starting
                0 `("node_b",)`      `node_b` is scheduled next
                1 `()`               No nodes are scheduled
                2 `()`               No nodes are scheduled

An empty tuple means there are no pending nodes in that snapshot. This
is useful when debugging interrupted workflows or understanding whether
execution has completed.

### C. `config`

``` python
config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_ns": "",
        "checkpoint_id": "1f1fbc1b-e474-6629-8002-b2ac742c6652"
    }
}
```

This identifies the checkpoint.

  Field             Purpose
  ----------------- --------------------------------------------
  `thread_id`       Identifies the graph execution thread
  `checkpoint_ns`   Identifies the graph or subgraph namespace
  `checkpoint_id`   Unique identifier for this checkpoint

Think of `thread_id` as the execution session and `checkpoint_id` as a
particular saved point within that session.

You can retrieve a particular checkpoint with `get_state`:

``` python
config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_id": "1f1fbc1b-e474-6629-8002-b2ac742c6652"
    }
}

snapshot = graph.get_state(config)
```

### D. `metadata`

``` python
metadata = {
    "source": "loop",
    "step": 2,
    "parents": {}
}
```

This provides information about how the checkpoint was created.

**`source`**

Common values include:

  -----------------------------------------------------------------------
  Source                              Meaning
  ----------------------------------- -----------------------------------
  `input`                             Checkpoint created from the initial
                                      graph input

  `loop`                              Checkpoint created during graph
                                      execution

  `update`                            Checkpoint created through an
                                      external state update, such as
                                      `update_state()`
  -----------------------------------------------------------------------

**`step`**

The graph execution step associated with the checkpoint.

In this example:

-   `-1`: Initial input.
-   `0`: First execution step.
-   `1`: Second execution step.
-   `2`: Subsequent execution step.

**`parents`**

Contains parent metadata, particularly useful when working with nested
graphs and checkpoint namespaces.

### E. `created_at`

``` python
created_at = "2026-12-19T15:34:56.479799+00:00"
```

The timestamp at which the checkpoint was created.

This is useful for:

-   Auditing execution history.
-   Tracking workflow duration.
-   Investigating when a particular state was reached.
-   Understanding the sequence of execution events.

### F. `parent_config`

For example:

``` python
parent_config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_ns": "",
        "checkpoint_id": "1f1fbc1b-e46f-6807-8001-29bfacbe3d79"
    }
}
```

This points to the preceding checkpoint in the checkpoint lineage.

The lineage in the supplied output can be represented as:

``` text
Checkpoint -1 (initial input)
       |
       v
Checkpoint  0 (after node_a)
       |
       v
Checkpoint  1 (after node_b)
       |
       v
Checkpoint  2 (subsequent final checkpoint)
```

You can use `parent_config` to navigate backward through the checkpoint
lineage. This is useful for debugging and time-travel workflows.

## 3. Understanding `PregelTask`

Consider the task information in checkpoint 0:

``` python
tasks = (
    PregelTask(
        id="9ecc68de-10e8-bc51-bee0-2dc91273a7c8",
        name="node_b",
        path=("__pregel_pull", "node_b"),
        error=None,
        interrupts=(),
        state=None,
        result={"foo": "b", "bar": ["b"]}
    ),
)
```

A `PregelTask` provides information about a task associated with the
checkpoint.

  Field          Explanation
  -------------- ------------------------------------------------
  `id`           Unique task execution identifier
  `name`         Node associated with the task
  `path`         Internal execution path
  `error`        Error information, if any
  `interrupts`   Interrupt information associated with the task
  `state`        Subgraph state, when applicable
  `result`       Task result, when available

### Important distinction: `values` vs `result`

In checkpoint 0:

**`StateSnapshot.values`:**

``` python
{
    "foo": "a",
    "bar": ["a"]
}
```

**`PregelTask.result`:**

``` python
{
    "foo": "b",
    "bar": ["b"]
}
```

These are different because `values` represents the committed graph
state at the checkpoint, whereas `result` represents the task's output.

The task output is not necessarily already reflected in the committed
state represented by that snapshot. The following checkpoint shows the
merged state:

``` python
{
    "foo": "b",
    "bar": ["a", "b"]
}
```

This distinction is particularly useful when debugging parallel nodes
and state reducers.

## 4. Why are there two final checkpoints with identical values?

Checkpoint 1 and checkpoint 2 both contain:

``` python
{
    "foo": "b",
    "bar": ["a", "b"]
}
```

Identical state values do not necessarily mean identical checkpoint
events.

LangGraph uses the Pregel execution model, in which execution progresses
through supersteps. A simplified view is:

1.  A node executes and produces a state update.
2.  The update is committed.
3.  The graph determines what should execute next.
4.  A subsequent execution cycle may create another checkpoint.

In this example, the two snapshots reflect separate execution boundaries
even though their committed values are identical. The exact checkpoint
sequence can depend on the graph's execution and persistence behavior.

## 5. Connecting checkpoints to time travel

Suppose `node_b` incorrectly classified a securities trade. You can
retrieve the state before `node_b` by selecting checkpoint 0:

``` python
config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_id": "1f1fbc1b-e46f-6807-8001-29bfacbe3d79"
    }
}

snapshot = graph.get_state(config)
```

You can resume from that checkpoint:

``` python
result = graph.invoke(
    None,
    config=config
)
```

You can also update the state at that checkpoint and then resume:

``` python
graph.update_state(
    config,
    {"foo": "corrected"}
)

result = graph.invoke(
    None,
    config=config
)
```

The update creates a new checkpoint lineage/branch rather than
overwriting the original historical checkpoint. The exact behavior of
the resumed execution depends on the graph's pending tasks and routing.

This is useful for backtesting, investigating incorrect agent decisions,
and testing alternative execution paths.

## 6. Quick reference

  Attribute         Mental model
  ----------------- --------------------------------------------------------
  `values`          What is my state?
  `next`            What executes next?
  `config`          Which checkpoint am I looking at?
  `metadata`        How was this checkpoint created?
  `created_at`      When was it created?
  `parent_config`   Which checkpoint preceded it?
  `tasks`           What task execution information is associated with it?
  `interrupts`      Is there an interruption to handle?

## 7. Suggested hands-on experiments

Try these three experiments to deepen your understanding of LangGraph
checkpointing:

1.  **Time travel:** Retrieve checkpoint 0 and inspect the state before
    `node_b`.
2.  **Forking:** Update `foo` at checkpoint 0, resume execution, and
    compare the new branch with the original.
3.  **Fault tolerance:** Introduce an error in `node_b`, restart the
    graph, and inspect how checkpoint history and task state behave.

## Key takeaway

A checkpoint is not simply a copy of your state. It is a persisted
execution boundary containing state, scheduling information, task
information, metadata, and lineage.

This is what makes LangGraph checkpointing powerful for
human-in-the-loop workflows, debugging, fault recovery, time travel, and
agentic workflow backtesting.
