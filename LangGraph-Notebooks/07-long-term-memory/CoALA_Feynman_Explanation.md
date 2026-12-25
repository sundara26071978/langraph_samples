# CoALA: Cognitive Architectures for Language Agents

## Explained using the Feynman technique

**Paper:** *Cognitive Architectures for Language Agents (CoALA)*\
**Authors:** Theodore R. Sumers, Shunyu Yao, Karthik Narasimhan and
Thomas L. Griffiths\
**Paper:** https://arxiv.org/pdf/2309.02427\
**Published:** Transactions on Machine Learning Research, February 2024

> This paper is not exclusively about memory. It proposes a complete
> cognitive architecture for LLM-based agents, with memory as one of its
> three central pillars.

## 1. The problem CoALA is solving

Imagine hiring a new employee in a bank. On their first day, they have
an LLM-like brain with enormous general knowledge. They can understand
instructions, read documents, answer questions and reason about
problems.

But they do not remember: - What they worked on yesterday. - Which
counterparties have recurring settlement issues. - What happened when a
previous trade failed. - Which procedures they learned from earlier
mistakes. - What they should do differently next time.

The key insight of CoALA is that an intelligent agent needs more than an
LLM. It needs a cognitive architecture that manages **memory, actions
and decision-making**.

The three pillars are:

1.  **Memory --- What do I know?**
2.  **Actions --- What can I do?**
3.  **Decision-making --- What should I do?**

This explanation focuses first on memory, then connects it to the other
two pillars.

## 2. The four types of memory

Think about how your own brain works. You have short-term memory for
what you are doing now, memories of past events, knowledge accumulated
over time, and skills or procedures you know how to perform.

CoALA describes four memory modules.

### 2.1 Working memory --- what am I doing right now?

Imagine an agent processing trade `TRD-1001`.

-   Counterparty: ABC Capital
-   Security: AAPL
-   Quantity: 100 shares
-   Settlement date: 18 February
-   Status: Awaiting settlement instruction verification

The agent needs to maintain this information while processing the trade.

``` python
working_memory = {
    "trade_id": "TRD-1001",
    "counterparty": "ABC Capital",
    "security": "AAPL",
    "quantity": 100,
    "settlement_date": "2025-02-18",
    "current_step": "SSI_VALIDATION",
    "kyc_status": "VERIFIED",
    "settlement_status": "PENDING",
    "active_goal": "Complete trade prematching"
}
```

The agent may call tools to: 1. Get trade details. 2. Get counterparty
details. 3. Get settlement instructions.

The results are added to working memory. The LLM receives the relevant
subset for its next decision.

**Feynman explanation:** Working memory is your desk. You put the
documents, calculations and information needed for the current task on
that desk. You do not put your entire life's knowledge there.

An important detail: working memory is not simply the LLM's context
window. It is a structured data store that persists across multiple LLM
calls. The prompt is constructed from selected variables in working
memory, and the LLM's outputs are parsed back into it.

### 2.2 Episodic memory --- what happened in the past?

Imagine the agent processed a previous trade with ABC Capital and
encountered a settlement mismatch.

``` text
Episode 001

Trade: TRD-0901
Counterparty: ABC Capital

Problem:
Settlement instruction mismatch.

Agent actions:
1. Retrieved settlement instructions.
2. Detected account mismatch.
3. Raised an exception.
4. Operations team corrected the instruction.

Final outcome:
Trade successfully matched.
```

This is episodic memory. It stores experiences, events and trajectories
from previous interactions.

Think of it as a diary of the agent.

When a new trade arrives from ABC Capital, the agent can retrieve the
previous episode and recognize that a similar issue has occurred.

Episodic memory does not necessarily mean storing every conversation. It
can store structured experiences, event sequences, successful or
unsuccessful trajectories, and task-specific examples.

### 2.3 Semantic memory --- what do I know?

Suppose the agent has processed 500 trades. After examining historical
episodes, it identifies a recurring pattern:

``` text
Knowledge:

ABC Capital has previously experienced
settlement instruction mismatches.

When processing trades for this counterparty,
validate the beneficiary account and
settlement location carefully.
```

This is semantic memory.

The key difference:

  -----------------------------------------------------------------------
  Episodic memory                     Semantic memory
  ----------------------------------- -----------------------------------
  A particular event                  Generalized knowledge

  Trade TRD-0901 failed validation    ABC Capital has a recurring SSI
                                      mismatch pattern

  What happened?                      What have I learned?

  Historical experience               Facts and inferred knowledge
  -----------------------------------------------------------------------

**Feynman explanation:** - Episodic memory is your diary. - Semantic
memory is what you learned from reading your diary.

You do not want an agent to retrieve 500 historical trade transactions
every time it processes a new trade. You want it to retrieve the
relevant experience or distilled knowledge, depending on the task.

Semantic memory can be initialized from external knowledge sources, such
as databases and documents, and subsequently updated with knowledge
learned from experience.

### 2.4 Procedural memory --- how do I do something?

Imagine you know how to drive a car. You do not need to read a manual
every time you change gears. You have learned a procedure.

Similarly, an agent needs to know how to execute a task.

``` python
def prematch_trade(trade_id):

    trade = get_trade_details(trade_id)

    counterparty = get_counterparty_details(
        trade.counterparty
    )

    ssi = get_settlement_instruction(
        counterparty.name,
        trade.security
    )

    validate_trade(trade, ssi)

    return generate_prematch_result()
```

This represents procedural knowledge.

The paper identifies two forms:

1.  **Implicit procedural knowledge:** knowledge encoded in the LLM's
    weights.
2.  **Explicit procedural knowledge:** knowledge encoded in the agent's
    code, prompts and action procedures.

Changing episodic or semantic memory is relatively straightforward.
Allowing an autonomous agent to modify its own execution code is much
riskier because it can introduce bugs or violate the designer's
intentions.

## 3. Compare all four memories in one example

Imagine a trade prematching agent receives a new trade.

  -----------------------------------------------------------------------
  Memory type                         Example
  ----------------------------------- -----------------------------------
  Working memory                      Trade TRD-1001 is being processed.
                                      SSI validation is pending.

  Episodic memory                     Previous trade TRD-0901 encountered
                                      an SSI mismatch with ABC Capital.

  Semantic memory                     ABC Capital has a history of SSI
                                      mismatches. Verify account details.

  Procedural memory                   Retrieve SSI, compare account
                                      details, validate settlement
                                      location and raise an exception
                                      when necessary.
  -----------------------------------------------------------------------

The four memories work together.

But how does the agent move information between these memories?

## 4. Retrieval, reasoning and learning

CoALA distinguishes between three internal operations. They are not
interchangeable.

  -----------------------------------------------------------------------
  Operation               What it does            Direction
  ----------------------- ----------------------- -----------------------
  Retrieval               Reads existing          Long-term → Working
                          long-term knowledge     

  Reasoning               Processes and updates   Working → Working
                          current context         

  Learning                Stores new information  Working → Long-term
                          for future use          
  -----------------------------------------------------------------------

Consider a new trade from ABC Capital.

### Step 1 --- Retrieval

The agent searches episodic and semantic memory. It finds: - A previous
settlement mismatch. - A known counterparty-specific validation concern.

It loads relevant information into working memory.

### Step 2 --- Reasoning

The LLM examines: - Current trade details. - Previous trade
experience. - Counterparty knowledge. - Current settlement instructions.

It concludes that the SSI requires additional verification. The
reasoning updates working memory.

### Step 3 --- Learning

Suppose the operations team confirms that the settlement instruction was
incorrect.

The agent records the new experience in episodic memory. After suitable
analysis and validation, it may update semantic memory with a
generalized observation.

This is how an agent can improve its future decisions without
necessarily retraining its LLM.

**Important:** The agent should not automatically convert every event
into permanent knowledge. Learning needs a selection process. A single
failed transaction might be an exception rather than a recurring
pattern.

The authors discuss several learning approaches, including adding
experiences to episodic memory, deriving semantic knowledge from
experiences, fine-tuning LLM parameters and updating agent code.

## 5. How does the agent decide what to do?

CoALA is more than a memory architecture. The authors distinguish
between internal and external actions.

### Internal actions

These operate on the agent's own memory and knowledge: - Retrieval: find
relevant historical information. - Reasoning: analyze current
information. - Learning: update long-term memory.

### External actions

These interact with the outside world: - Retrieve trade details through
APIs. - Query counterparty information. - Validate settlement
instructions. - Communicate with operations. - Raise a trade exception.

A conceptual decision cycle:

1.  **Observe:** Receive a new trade or external event.
2.  **Retrieve:** Retrieve relevant information from long-term memory.
3.  **Reason and plan:** Generate possible actions and evaluate them.
4.  **Select:** Choose the appropriate action.
5.  **Execute:** Perform an external action or update long-term memory.
6.  **Observe feedback:** Capture the result and start another decision
    cycle.

Example:

``` text
New trade received
       |
       v
Retrieve historical SSI issues
       |
       v
Reason about current trade
       |
       v
Propose validation actions
       |
       v
Evaluate and select action
       |
       v
Call settlement validation API
       |
       v
Receive API response
       |
       v
Update working memory
       |
       v
Continue decision cycle
```

The paper discusses planning that can involve proposing alternatives,
evaluating them and selecting an action before execution.

## 6. Mapping CoALA to LangGraph

The following is an engineering mapping, not a claim that LangGraph
implements CoALA automatically.

  CoALA concept        Possible LangGraph implementation
  -------------------- ----------------------------------------------
  Working memory       Graph state
  Episodic memory      Persistent event/trajectory store
  Semantic memory      Vector database + relational knowledge store
  Procedural memory    Agent code, tools, prompts and skills
  Retrieval            Retriever nodes / tools
  Reasoning            LLM nodes
  Learning             Memory extraction and write nodes
  Decision-making      Conditional edges, routing and agent loop
  External grounding   Tools and API integrations

### Conceptual architecture

``` text
             Trade Prematching Graph State
          (current trade, goal, intermediate results)
                         |
              +----------+----------+
              |                     |
        Episodic store         Semantic store
       Past trade outcomes    Learned facts and
        and trajectories      counterparty knowledge
              |                     |
              +----------+----------+
                         |
              Retrieval + Reasoning
                  + Planning
                         |
                  Action execution
             (tools, APIs, validation,
                 human approval)
                         |
                Learning / Memory update
                         |
             Persist episode and validated
                    knowledge
```

The graph coordinates memory operations, reasoning and external actions.

### Checkpointing is not the same as long-term memory

This distinction is particularly important when working with LangGraph's
SQLite checkpointer and state history.

**Scenario A: Checkpoint**

A trade agent processes TRD-1001. It reaches SSI validation and gets
interrupted for human approval. The graph saves its state. When resumed,
it continues from the saved execution state.

This is primarily persistence of the current workflow.

**Scenario B: Episodic memory**

Three weeks later, another trade arrives from ABC Capital. The agent
retrieves a previous trade's history to understand what happened and use
that experience in its current decision.

This is long-term episodic memory.

  -----------------------------------------------------------------------
  Feature                 Checkpoint              Episodic memory
  ----------------------- ----------------------- -----------------------
  Purpose                 Resume execution        Learn from past
                                                  experience

  Scope                   Workflow/thread         Across relevant tasks

  Content                 Graph state and         Historical experiences
                          execution metadata      

  Retrieval               Thread/checkpoint ID    Relevance, recency,
                                                  importance

  Typical storage         SQLite/Postgres         Database/event store
                          checkpointer            
  -----------------------------------------------------------------------

Similarly, a vector database containing counterparty knowledge is not
automatically episodic memory. It is more naturally semantic memory if
it contains generalized facts.

**Recommendation:** Keep workflow persistence, episodic memory and
semantic memory as separate architectural concerns, even if you
initially use the same database infrastructure.

## 7. Research examples that illustrate CoALA

The paper uses existing agent systems to demonstrate its concepts. Three
examples are particularly useful.

### 7.1 Generative Agents

Demonstrates episodic and semantic memory. Agents remember experiences,
retrieve relevant memories and reflect to generate higher-level
insights.

Research: Park et al., 2023.

### 7.2 Reflexion

Demonstrates learning from failure. The agent reflects on unsuccessful
attempts and stores textual feedback to improve future attempts.

Research: Shinn et al., 2023.

### 7.3 Voyager

Demonstrates procedural memory. It builds a skill library containing
reusable executable skills and retrieves them when needed.

Research: Wang et al., 2023.

These examples help illustrate why memory should not be treated as
simply a vector database.

## 8. Research gaps and limitations

From an enterprise architecture perspective, several areas need
attention.

  -----------------------------------------------------------------------
  Research gap                        Why it matters in banking
  ----------------------------------- -----------------------------------
  Adaptive retrieval                  Select the right historical
                                      experience for the current trade

  Memory management                   Decide what to retain, update or
                                      discard

  Unlearning                          Remove outdated or incorrect
                                      knowledge

  Procedural learning                 Safely learn and update agent
                                      skills

  Decision-making                     Decide when to retrieve, reason,
                                      learn or act
  -----------------------------------------------------------------------

Memory creation is not enough. An enterprise agent must also know: -
When to write a memory. - When to retrieve it. - How to evaluate its
reliability. - When to update it. - When to delete or invalidate it.

For example, a counterparty's settlement instruction might change. An
old memory should not override the authoritative, current SSI record.

This leads to an important enterprise design principle:

> **Memory should provide context, not replace authoritative systems of
> record.**

For trade prematching: - Current trade status should come from the trade
management system. - Current SSI should come from the authoritative SSI
source. - Historical failures can come from episodic memory. -
Generalized patterns can come from semantic memory. - Execution
procedures should be governed and version-controlled.

The paper also discusses the risks of autonomous changes to procedural
memory and the underexplored problem of unlearning.

## 9. Feynman knowledge check

Try answering these questions without looking at the explanations.

1.  An agent remembers that trade TRD-1001 failed because of an SSI
    mismatch. Which memory is this?
    -   **Answer:** Episodic memory. It is a specific historical
        experience.
2.  The agent learns that ABC Capital has a recurring SSI mismatch
    pattern. Which memory?
    -   **Answer:** Semantic memory. It is generalized knowledge
        extracted from experience.
3.  The agent knows the sequence of API calls and validations needed to
    prematch a trade. Which memory?
    -   **Answer:** Procedural memory. Execution skills and procedures
        belong here.
4.  The agent retrieves a previous failed trade and loads it into its
    current context. What operation is this?
    -   **Answer:** Retrieval. It reads long-term memory into working
        memory.
5.  A LangGraph SQLite checkpoint allows an interrupted trade workflow
    to resume. Is this automatically episodic memory?
    -   **Answer:** No. A checkpoint persists execution state. Episodic
        memory stores experiences for future decision-making.

## 10. Final takeaway

If I had to summarize this research paper in five sentences:

1.  An LLM alone is not a complete intelligent agent because it is
    fundamentally stateless between calls.
2.  An agent needs working memory to manage its current task and
    long-term memory to retain experiences, knowledge and skills.
3.  Retrieval brings past knowledge into the current context; reasoning
    processes it; learning stores new information for future use.
4.  A decision-making loop coordinates internal cognitive operations
    with external actions.
5.  A capable agent should improve through experience, while maintaining
    control over what it remembers and how it changes its behavior.

**The most important architectural insight:** Don't design memory as
simply a RAG layer attached to an LLM. Design memory as a set of
distinct cognitive capabilities with explicit read, write, update and
retrieval mechanisms.

## Suggested further study

Given the focus on LangGraph, agentic banking systems and enterprise
memory, this is a useful learning sequence:

1.  **CoALA** --- understand the overall cognitive architecture.
2.  **Generative Agents** --- study episodic memory, reflection and
    memory retrieval.
3.  **Reflexion** --- understand how agents learn from failures.
4.  **LangGraph long-term memory** --- implement persistent semantic and
    episodic memory.
5.  **Enterprise memory governance** --- design memory lifecycle,
    isolation, provenance, retention and unlearning.

A practical exercise is to build a small LangGraph trade prematching
agent with separate working, episodic and semantic memory, then test
whether it can use a previous trade failure to improve its handling of a
new trade.

------------------------------------------------------------------------

## References

-   Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L.
    (2023/2024). *Cognitive Architectures for Language Agents (CoALA).*
    https://arxiv.org/abs/2309.02427
-   Park et al. (2023). *Generative Agents: Interactive Simulacra of
    Human Behavior.*
-   Shinn et al. (2023). *Reflexion: Language Agents with Verbal
    Reinforcement Learning.*
-   Wang et al. (2023). *Voyager: An Open-Ended Embodied Agent with
    Large Language Models.*
