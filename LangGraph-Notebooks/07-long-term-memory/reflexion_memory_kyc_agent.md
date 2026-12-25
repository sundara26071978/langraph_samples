# Reflexion Memory: Learning from Failures in Agentic AI

## 1. Purpose

This note captures the discussion of the 2023 research paper
**"Reflexion: Language Agents with Verbal Reinforcement Learning"** and
its application to a KYC document-extraction agent used for credit
granting.

**Core idea:** An agent should not merely retry after failure. It should
analyze why it failed, create an actionable lesson, retain that lesson,
and use it to improve future attempts.

Reflexion does not require updating the LLM's neural-network weights. It
uses natural-language feedback and memory to guide subsequent attempts.

Paper: https://arxiv.org/abs/2303.11366

## 2. Reflexion in simple terms

Imagine an agent writes code, runs it, and receives a failing test
result.

A basic retry loop tells the agent:

> This test failed. Try again.

A Reflexion-style loop asks:

-   What went wrong?
-   What evidence explains the failure?
-   What should change in the next attempt?
-   Can this lesson help with future tasks?

The generated reflection is stored and supplied to the Actor in a later
trial.

## 3. The three components

### 3.1 Actor

The Actor performs the task. It may generate code, extract document
fields, plan actions, or call tools.

It receives: - The current task and observations. - Relevant context. -
Previous reflections, when available.

### 3.2 Evaluator

The Evaluator determines whether the result satisfies the task's success
criteria.

Possible evaluators include: - Unit tests. - Deterministic business
rules. - Schema validators such as Pydantic. - Environment feedback. - A
model-based judge, where appropriate.

The evaluator provides a success/failure signal and supporting evidence.
It does not necessarily diagnose the root cause.

### 3.3 Self-Reflection

The reflection component analyzes the task, execution trajectory, and
evaluation feedback. It creates an actionable natural-language lesson.

A useful reflection should explain: - The observed failure. - The likely
cause, grounded in evidence. - What should be done differently. - Any
limits or uncertainty in the conclusion.

The reflection is retained in memory and made available to a later
attempt.

## 4. The Reflexion loop

1.  Receive a task.
2.  Retrieve relevant previous reflections.
3.  Actor attempts the task.
4.  Evaluator checks the result.
5.  If successful, return the result.
6.  If unsuccessful, analyze the trajectory and feedback.
7.  Generate and store a reflection.
8.  Retry within a bounded limit, using the new reflection.

Conceptually:

``` text
Task
  |
  v
Retrieve previous reflections
  |
  v
Actor executes
  |
  v
Evaluator checks result
  |
  +---- success ----> Finish
  |
  +---- failure
          |
          v
     Self-reflection
          |
          v
     Store lesson
          |
          v
     Bounded next attempt
```

A reflection is useful only if it changes subsequent behavior. Repeating
the same prompt with the same error message is ordinary retrying, not
meaningful learning.

## 5. Reflexion versus traditional reinforcement learning

  -----------------------------------------------------------------------
  Dimension               Traditional             Reflexion
                          reinforcement learning  
  ----------------------- ----------------------- -----------------------
  Feedback                Often a numerical       Reward/evaluation plus
                          reward                  verbal feedback

  Learning mechanism      Policy or value         Natural-language
                          optimization            reflection in memory

  Model weights           Often updated during    Weight updates are not
                          training                required

  Interpretability        Depends on the method   Reflections are
                                                  readable

  Guarantee of            Depends on algorithm    No guarantee;
  improvement             and setup               reflections can be
                                                  wrong
  -----------------------------------------------------------------------

The paper describes verbal feedback as a kind of semantic gradient: it
gives the model a textual direction for changing its behavior rather
than requiring a numerical gradient update.

## 6. Applying the idea to a KYC document-extraction agent

### 6.1 Existing use case

The agent extracts structured information from: - Sales agreements. -
Bank statements.

It returns a complex structured output. Pydantic validates: - Mandatory
fields. - Data types. - Schema constraints.

When validation fails, the system converts the errors into a corrective
prompt and retries the LLM call until the output validates or the retry
limit is exhausted.

### 6.2 Is this Reflexion?

**Assessment: It is validation-guided iterative refinement, closely
related to the Actor--Evaluator--feedback pattern in Reflexion, but it
is not a complete Reflexion implementation by itself.**

The mapping is:

  -----------------------------------------------------------------------
  Reflexion component                 Existing KYC implementation
  ----------------------------------- -----------------------------------
  Actor                               LLM document-extraction call

  Evaluator                           Pydantic validation

  Feedback                            Missing-field and type-validation
                                      errors

  Self-Reflection                     Usually absent as a distinct
                                      failure-analysis step

  Reflection memory                   Usually absent if feedback is only
                                      kept in the current retry context

  Future-task learning                Not present unless lessons are
                                      retained and retrieved across
                                      documents
  -----------------------------------------------------------------------

The current mechanism corrects the output for the current document.
Reflexion adds explicit analysis and reusable lessons that can influence
future documents.

### 6.3 Example of current validation-driven correction

Suppose the expected schema is:

``` python
class SalesAgreement(BaseModel):
    agreement_number: str
    buyer_name: str
    seller_name: str
    annual_revenue: float
    contract_start_date: date
    contract_end_date: date
```

The LLM returns:

``` json
{
  "agreement_number": "SA-1001",
  "buyer_name": "ABC Ltd",
  "seller_name": "XYZ Ltd",
  "annual_revenue": "USD 5 Million",
  "contract_start_date": "01-01-2026"
}
```

The validation feedback might say:

``` text
1. annual_revenue must be represented as a numeric value.
2. contract_end_date is missing.
Return the corrected structured output.
```

This is useful corrective feedback. However, it does not necessarily
explain why the model missed the date or how to avoid similar errors on
future documents.

### 6.4 A Reflexion-style improvement

An explicit reflection could be:

``` text
Failure analysis:

The extraction returned a currency-formatted
string instead of the required numeric representation.
It also did not identify a contract end date.

Lessons for future sales agreement extraction:

1. Normalize currency-formatted financial values
   according to the output schema.
2. Search contract duration, expiration and
   termination clauses when extracting the end date.
3. Distinguish information absent from the source
   from information missed during extraction.
4. Never invent values merely to satisfy a mandatory field.
```

This reflection can be stored and retrieved for later sales agreements.

## 7. Important KYC design distinction: validation is not factual correctness

A Pydantic-valid value may still be factually wrong.

For example:

``` json
{
  "annual_revenue": 5000000
}
```

This is a valid numeric value, but it does not establish that: - The
source document actually states USD 5 million. - The value represents
annual revenue rather than total contract value. - The currency and
reporting period were interpreted correctly.

Therefore, separate at least three evaluation dimensions:

1.  **Schema validity:** Are fields present and correctly typed?
2.  **Evidence grounding:** Is each extracted value supported by the
    source document, ideally with page, section or text-span evidence?
3.  **Business correctness:** Does the value satisfy domain-specific
    interpretation and consistency rules?

A mandatory field in a schema does not imply that the source document
contains that information.

Distinguish: - Missing from extraction. - Missing from source
document. - Ambiguous or illegible. - Conflicting across documents.

Do not encourage the LLM to hallucinate merely to satisfy the schema.

## 8. Recommended error classification

Not every validation error should trigger the same response.

  -----------------------------------------------------------------------
  Error category          Example                 Recommended handling
  ----------------------- ----------------------- -----------------------
  Structural              Wrong data type         Deterministic
                                                  normalization where
                                                  safe; otherwise
                                                  targeted retry

  Extraction              Contract end date not   Targeted re-extraction
                          extracted               using relevant document
                                                  sections

  Source-level            Revenue absent from     Mark unavailable
                          document                according to the
                                                  schema/business rules

  Ambiguity               Multiple possible end   Request disambiguation
                          dates                   or route for review

  Conflict                Agreement and bank      Preserve both sources
                          statement disagree      and escalate according
                                                  to policy
  -----------------------------------------------------------------------

A retry should be bounded. A persistent source-level absence should not
lead to endless LLM calls.

## 9. Proposed architecture: validation plus governed reflection

``` text
Document ingestion
      |
      v
Retrieve relevant extraction lessons
      |
      v
LLM structured extraction
      |
      v
Multi-layer evaluation
  - Pydantic/schema validation
  - Evidence-grounding validation
  - Business-rule validation
      |
      +---- Pass ----> Return extraction
      |
      +---- Fail
              |
              v
       Classify failure
              |
       +------+------+
       |             |
  Recoverable     Source absent,
  extraction      ambiguous or
  error           conflicting
       |             |
       v             v
 Targeted retry   Review / explicit
       |          unavailable status
       v
 Re-evaluate
       |
       v
Reflection on recurring or informative failure
       |
       v
Governed memory update
```

Keep the existing validation-driven retry mechanism. Add reflection as a
separate learning loop, rather than making every extraction failure
trigger a costly reflection call.

## 10. Episodic and semantic memory for KYC

### Episodic memory

Stores individual extraction experiences, including evidence and
outcomes.

Example:

``` python
{
    "document_type": "sales_agreement",
    "field": "annual_revenue",
    "failure_type": "currency_string_not_normalized",
    "source_evidence": "USD 5 Million",
    "resolution": "normalized to numeric value with currency retained separately",
    "outcome": "validated",
    "model_version": "extraction-model-version",
    "prompt_version": "prompt-version"
}
```

### Semantic memory

Stores validated, generalized extraction knowledge.

Example:

``` python
{
    "document_type": "sales_agreement",
    "field": "annual_revenue",
    "guidance": (
        "Distinguish annual revenue from total agreement value. "
        "Normalize numeric representation and preserve currency "
        "and reporting period."
    )
}
```

Do not automatically promote every failure into semantic knowledge. A
single error may be an isolated event. Promote lessons only after
suitable evidence, validation and governance.

## 11. LangGraph implementation mapping

  Concept           Possible implementation
  ----------------- -----------------------------------------------
  Actor             Extraction LLM node
  Evaluator         Pydantic and deterministic validation nodes
  Self-Reflection   Reflection LLM node
  Working memory    LangGraph state
  Episodic memory   Persistent database or event store
  Semantic memory   Governed knowledge store / retrieval system
  Retrieval         Memory retrieval node
  Retry             Conditional graph edges with bounded attempts
  Human review      Interrupt / human-in-the-loop node

Illustrative state:

``` python
from typing import TypedDict

class KYCState(TypedDict):
    document: dict
    document_type: str
    extracted_data: dict
    field_evidence: dict
    validation_errors: list
    evaluation: dict
    reflections: list
    attempt: int
    status: str
```

Illustrative nodes:

``` python
def actor(state):
    # Extract fields using document, schema,
    # evidence requirements and relevant lessons.
    result = extraction_llm.invoke({
        "document": state["document"],
        "document_type": state["document_type"],
        "previous_lessons": state["reflections"],
    })
    return {"extracted_data": result}


def evaluator(state):
    # Run schema, evidence and business validation.
    result = evaluate_extraction(
        state["extracted_data"],
        state["document"],
    )
    return {
        "evaluation": result,
        "validation_errors": result["errors"],
    }


def self_reflection(state):
    # Analyze evidence, trajectory and failure category.
    lesson = reflection_llm.invoke({
        "document_type": state["document_type"],
        "errors": state["validation_errors"],
        "evaluation": state["evaluation"],
    })
    return {
        "reflections": state["reflections"] + [lesson]
    }
```

This is illustrative pseudocode, not a complete production graph. In
particular, memory retrieval, persistence, retry routing, provenance and
governance need to be implemented separately.

## 12. Enterprise safeguards

For a credit-granting KYC workflow, recommended controls include:

  -----------------------------------------------------------------------
  Control                             Purpose
  ----------------------------------- -----------------------------------
  Provenance                          Retain source document,
                                      page/section evidence and
                                      extraction version

  Memory isolation                    Separate tenant, business unit and
                                      workflow contexts as required

  Memory validation                   Verify lessons before reuse

  Policy enforcement                  Apply access and action policies,
                                      potentially using OPA/Rego

  Learning governance                 Human approval for operationally
                                      significant lessons

  Retention and deletion              Apply regulatory and enterprise
                                      retention policies

  Versioning                          Track prompt, schema, model and
                                      memory versions
  -----------------------------------------------------------------------

A failed extraction should not automatically become a claim about a
customer or business. The system must distinguish model failure,
source-document quality issues, and genuine business facts.

## 13. How to measure whether Reflexion helps

Compare two versions against the same held-out document dataset:

-   Baseline: current Pydantic validation and corrective retry loop.
-   Experiment: baseline plus governed reflection retrieval and memory
    updates.

Measure:

  -----------------------------------------------------------------------
  Metric                              What it tells you
  ----------------------------------- -----------------------------------
  Field-level extraction accuracy     Whether individual fields are
                                      correct

  Mandatory-field completeness        Whether required information is
                                      extracted or correctly marked
                                      unavailable

  Schema pass rate                    Whether output satisfies the schema

  Evidence-grounded accuracy          Whether values are supported by the
                                      document

  Average LLM calls per document      Cost and efficiency

  Retry rate                          How often correction is needed

  Repeated failure rate               Whether recurring errors decline

  Hallucination rate                  Whether the agent invents
                                      unsupported values

  Latency and token usage             Operational impact
  -----------------------------------------------------------------------

The most informative learning metric is **repeated failure rate on
unseen documents**.

If the reflection-enabled agent makes fewer repeated mistakes without
increasing hallucinations, cost or latency excessively, that is evidence
that memory-based learning adds value.

## 14. Final assessment

The existing KYC implementation is a strong foundation:

-   Actor: LLM extraction.
-   Evaluator: Pydantic.
-   Feedback: validation errors.
-   Iterative correction: bounded retry loop.

To move toward Reflexion, add:

1.  Explicit failure analysis.
2.  Actionable reflection generation.
3.  Persistent episodic memory.
4.  Retrieval of relevant lessons across future documents.
5.  Governed promotion of repeated lessons into semantic memory.
6.  Evaluation of whether the lessons improve future extraction.

**The central distinction:**

A retry mechanism corrects the current output. A Reflexion-style
learning mechanism attempts to improve future behavior using lessons
from previous failures.

For the KYC agent, the recommended path is to retain validation-driven
retries and add a separate, governed learning loop across
document-processing tasks.
