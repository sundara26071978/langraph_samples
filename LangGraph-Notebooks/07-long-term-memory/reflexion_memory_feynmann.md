# **Reflexion: How AI Agents Learn from Their Failures**

Let's study **Reflexion** using the Feynman technique.

**Paper:** *Reflexion: Language Agents with Verbal Reinforcement Learning*

Authors: Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan and Shunyu Yao.

Published in 2023.

[Read the original research paper (arXiv)](https://arxiv.org/abs/2303.11366?utm_source=chatgpt.com)

## **1. First, understand the problem**

Imagine you are interviewing a software engineer.

You ask them to write a Python function to find the maximum element in a list.

They write:

```python
def find_max(numbers):
    maximum = 0

    for n in numbers:
        if n > maximum:
            maximum = n

    return maximum
```

You test it:

```python
print(find_max([-10, -5, -2]))
```

Expected output:

```plaintext
-2
```

Actual output:

```plaintext
0
```

The engineer failed.

Now imagine you give them another attempt.

They write exactly the same code.

They fail again.

Why?

Because they did not learn anything from their previous failure.

This is precisely the problem Reflexion tries to solve.

**The central idea: Instead of simply asking an LLM to try again, make it reflect on why it failed, store that reflection, and use it to guide the next attempt.**

An important distinction:

Reflexion does not necessarily update the LLM's neural network weights. It uses natural-language feedback as a form of verbal reinforcement learning.

## **2. The three components of Reflexion**

The paper introduces three components that work together.

## **Reflexion architecture**

**1. Actor**

Generates actions and executes the task.

What should I do?

**2. Evaluator**

Checks whether the outcome is correct.

Did I succeed?

**3. Self-Reflection**

Analyzes failures and creates actionable feedback.

What went wrong, and what should I change?

Store reflection in episodic memory

**Reflective memory**

Lessons from previous attempts

Next trial: Actor receives previous reflections

Let's understand these with the Python example.

### **Component 1: Actor**

The Actor is the LLM responsible for solving the task.

It receives:

- The original problem.
- Current observations.
- Previous reflections, if available.

It generates code, calls tools or performs actions.

In our example, it generates:

```python
def find_max(numbers):
    maximum = 0

    for n in numbers:
        if n > maximum:
            maximum = n

    return maximum
```

### **Component 2: Evaluator**

The Evaluator checks the result.

It can use:

- Unit tests.
- Exact-match comparison.
- Environment feedback.
- Rule-based heuristics.
- Another LLM acting as a judge.

For our example:

```python
test_cases = [
    ([1, 2, 3], 3),
    ([-10, -5, -2], -2),
    ([0, 0], 0)
]
```

The evaluator executes the generated function and discovers that the second test fails.

It produces a reward or evaluation signal.

```python
evaluation = {
    "success": False,
    "passed": 2,
    "failed": 1,
    "feedback": "Incorrect result for negative numbers"
}
```

Notice something important.

The evaluator doesn't necessarily know how to fix the problem. Its responsibility is to determine whether the task succeeded and provide evidence.

### **Component 3: Self-Reflection**

This is the most interesting component.

The Self-Reflection model receives:

1. Original task.
2. Actor's generated solution.
3. Execution trajectory.
4. Evaluator's feedback.
5. Previous reflections.

It produces a natural-language lesson.

For example:

```plaintext
Reflection:

The implementation incorrectly initializes
the maximum value to zero.

This assumes that the input contains at least
one non-negative number.

The algorithm fails when every number is negative.

Improvement:
Initialize the maximum value using the first
element of the list instead of zero.

Remember to test negative-only inputs.
```

This reflection is stored in memory.

In the next trial, the Actor receives this reflection and generates an improved implementation:

```python
def find_max(numbers):
    maximum = numbers[0]

    for n in numbers[1:]:
        if n > maximum:
            maximum = n

    return maximum
```

Now the test passes.

**The important difference:** The agent doesn't merely know that it failed. It has a textual explanation of why it failed and an actionable suggestion for the next attempt.

This is the fundamental contribution of Reflexion. The paper describes the Actor, Evaluator and Self-Reflection model as separate conceptual roles, although they can be implemented using the same underlying LLM.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1



## **3. How does Reflexion actually work across multiple trials?**

Let's understand the algorithm.

The paper represents the agent's behavior as a trajectory:

\\[ \tau_t = [a_0,o_0,a_1,o_1,\ldots,a_n,o_n] \\]

Where:

- \\(a_i\\) = action taken by the agent.
- \\(o_i\\) = observation received from the environment.
- \\(\tau_t\\) = complete execution trajectory for trial \\(t\\).

The evaluator calculates a reward:

\\[ r_t = M_e(\tau_t) \\]

The Self-Reflection model then generates:

\\[ sr_t = M\_{sr}(\tau_t,r_t,mem) \\]

The reflection is appended to memory:

\\[ mem\_{t+1} = mem_t \cup \\{sr_t\\} \\]

The Actor uses this updated memory in the next attempt.

### **Visualizing the iterations**

## **Learning through trial and error**

**Trial 1**

Failed

Actor generates incorrect code.\
&#x20;     Evaluator detects negative-number failure.

Reflection 1: Do not initialize maximum to zero.

**Trial 2**

Failed

Actor fixes initialization but forgets to handle an empty input.

Reflection 2: Define and validate empty-input behavior.

**Trial 3**

Passed

Actor uses the previous lessons and produces a correct implementation for the defined input contract.

**Result:** The agent has improved its behavior using stored textual experience, without updating model weights.

In the actual paper, the authors generally limit the number of stored reflections to a small number (typically 1–3) to control context-window usage.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.neurips.cc\&sz=32)

papers.neurips.cc+1



## **4. What makes Reflexion different from traditional reinforcement learning?**

This is a critical distinction.

In traditional reinforcement learning, an agent typically learns through rewards and updates its policy or value estimates.

In Reflexion, the agent receives feedback and converts it into natural-language lessons.

| Dimension        | Traditional RL            | Reflexion                          |
| ---------------- | ------------------------- | ---------------------------------- |
| Feedback         | Reward signal             | Reward plus verbal feedback        |
| Learning         | Policy/value optimization | Reflection stored in memory        |
| Model weights    | Often updated             | Not required                       |
| Interpretability | Depends on method         | Reflections are readable           |
| Training cost    | Can be substantial        | Can learn at inference time        |
| Guarantee        | Depends on algorithm      | No formal guarantee of improvement |

Consider these two feedback signals:

**Traditional RL:**

```plaintext
Reward = -1
```

The agent knows it failed, but the scalar reward alone doesn't explain why.

**Reflexion:**

```plaintext
Failure:
The settlement validation failed because
the beneficiary account did not match.

Lesson:
Retrieve the authoritative SSI before
comparing the beneficiary account.
Do not reuse an unverified cached instruction.
```

The second feedback is much more actionable for an LLM.

The authors describe verbal feedback as a kind of *semantic gradient*: it gives the model a textual direction for changing its behavior, rather than requiring a numerical gradient update.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

doi.org+1



## **5. What experiments did the authors perform?**

The paper evaluates Reflexion across three broad categories.

[ALFWorld: Interactive aligned text and embodied worlds. An example with... | Download Scientific Diagram](https://images.openai.com/static-rsc-4/LZ8h66lYA6BYInQXTETBUJJsgWSCkLmnGruwwy-aFEtqaNO4A4w_KzE1USFNkfY9STqAq0crJBEr2M1EheA0i9mGv9i2TfipVFFBQEpj9rQ7bTvJ14fd-qfRiz-tbnUCZEdRIHHyM5olmbl0xj_L6m7NM7j9HZKsfMICWfatZ9I?purpose=inline)

**A. Sequential decision-making — ALFWorld**

An agent performs household tasks in a simulated environment.

Example: Find an object, pick it up and put it in the correct location.

The agent learns from failed action sequences and improves its future plans.

[An example of HotpotQA data. | Download Scientific Diagram](https://images.openai.com/static-rsc-4/QpQ3xfXaYnbGoRcXGcLuMI1qHrt72FYUQSjeDNZcywNeQl7eZFEwpZgcw3PLhLxj8CnvPXPUwvbpP5BG1PDG5Gr3ZeRHVKIYzuF7JoB3lLCUPLYbqxyCjPuJPFvo0GA1q-KvsdWrP7PTq_waT60f_-EzK20bdGPQnTxrjB9nnuY?purpose=inline)

**B. Knowledge-intensive reasoning — HotPotQA**

The agent answers questions requiring information from multiple sources.

It reflects on unsuccessful reasoning and improves subsequent answers.

[A Definitive Guide to Automated Unit Testing in 2026](https://images.openai.com/static-rsc-4/HAXYoiaaYzFOMh3VxNq1t49sysmVPjyJ0zHP6apUFGkZKJDYoDm8Nxe53C2al6gtzP83VE3hbSqnGPlgNBUCtkHKJogEOWrnJVrXYmrFbH6ks0X5K2tX04gIAyzvryEHetRw8VWSsdtPknJvkmFy93ZL14N5PfN5jG6WSoEPNzk?purpose=inline)

**C. Programming — HumanEval and LeetCodeHardGym**

The agent writes programs, executes tests and uses feedback from failures to correct its implementation.

Some reported results from the paper:

## **Reported experimental improvements**

**ALFWorld**

# **+22 percentage points**

Improvement over the baseline in decision-making tasks.

**HotPotQA**

# **+20 percentage points**

Improvement in reasoning performance.

**HumanEval**

# **91%**

Reported pass\@1 accuracy, compared with 80% for the GPT-4 baseline used in the paper.

These are results reported in the 2023 research paper, not current model benchmarks.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+2

The interesting takeaway is that Reflexion was useful beyond coding. It improved sequential planning and knowledge-intensive reasoning too.

## **6. Applying Reflexion to Securities Trade Prematching**

Let's bring this into your Agentic AI implementation at the bank.

Imagine an agent processing a trade.

**Scenario: Settlement instruction mismatch**

Trade details:

```python
trade = {
    "trade_id": "TRD-1001",
    "counterparty": "ABC Capital",
    "security": "AAPL",
    "quantity": 100,
    "settlement_date": "2025-02-18"
}
```

The agent attempts to validate the settlement instruction.

### **Trial 1: Failure**

The agent retrieves an old SSI from a cached source.

It compares the beneficiary account and discovers a mismatch.

The evaluator identifies the failure.

```python
evaluation = {
    "success": False,
    "failure_type": "SSI_MISMATCH",
    "evidence": {
        "expected_account": "ACC-100",
        "retrieved_account": "ACC-200"
    }
}
```

### **Self-reflection**

The reflection model generates:

```plaintext
The validation failed because the agent
used an outdated cached settlement instruction.

In future attempts:

1. Retrieve the current SSI from the
   authoritative settlement instruction system.

2. Verify its effective date.

3. Compare beneficiary account and
   settlement location.

4. Never use an unverified cached SSI.
```

This becomes an episodic memory entry.

### **Trial 2: Improved execution**

The Actor retrieves the previous reflection.

It now retrieves the authoritative SSI, checks its effective date and performs the comparison.

The trade passes validation.

The important point is that the agent has learned a better execution strategy from its previous failure.

However, in banking, we should not blindly retry a failed financial operation. The example represents a validation workflow, not permission to repeat an external financial transaction.

## **7. Implementing Reflexion in LangGraph**

Here is how I would structure it architecturally.

## **LangGraph Reflexion workflow**

**START / New trade**

**Load previous reflections**

Retrieve episodic memory

**Actor node**

Plan and execute prematching

**Evaluator node**

Validate outcome using deterministic checks

**Success**

Finish workflow

**Failure**

Reflect on failure

**Self-reflection node**

Generate actionable lessons

**Persist episodic memory**

Store evidence and reflection

Bounded retry, where permitted

### **Illustrative LangGraph state**

```python
from typing import TypedDict

class ReflexionState(TypedDict):
    task: dict
    trajectory: list
    evaluation: dict
    reflections: list
    attempt: int
    success: bool
    final_result: dict
```

### **Three important nodes**

```python
def actor(state):
    # Use task + previous reflections
    # Generate plan and execute permitted actions
    return {
        "trajectory": [...],
        "attempt": state["attempt"] + 1
    }


def evaluator(state):
    # Deterministic business validation
    result = validate_prematching(
        state["trajectory"]
    )

    return {
        "evaluation": result,
        "success": result["success"]
    }


def self_reflection(state):
    # LLM analyzes failed trajectory
    # and evaluator feedback
    lesson = reflection_llm.invoke({
        "task": state["task"],
        "trajectory": state["trajectory"],
        "evaluation": state["evaluation"]
    })

    return {
        "reflections": state["reflections"] + [lesson]
    }
```

The conditional routing would be:

```python
def route_after_evaluation(state):

    if state["success"]:
        return "finish"

    if state["attempt"] >= 3:
        return "human_review"

    return "reflect"
```

This is a simplified illustration; production implementation needs additional nodes for memory retrieval, persistence, policy checks and controlled execution.

### **What I would add for an enterprise banking implementation**

Reflexion is a learning pattern, not a complete enterprise governance framework.

I would introduce five controls:

| Control             | Implementation                                       |
| ------------------- | ---------------------------------------------------- |
| Memory provenance   | Store source, trade ID and evidence                  |
| Memory isolation    | Separate tenant, desk and workflow memories          |
| Memory validation   | Validate lessons before promoting them               |
| Policy enforcement  | Apply OPA/Rego before external actions               |
| Learning governance | Human approval for operationally significant lessons |

One particularly important distinction:

A failed trade should not automatically teach the agent that a particular counterparty is unreliable.

The failure might have been caused by:

- Incorrect reference data.
- A temporary API failure.
- An outdated SSI.
- A genuine counterparty issue.

The reflection process must identify the root cause rather than simply generalize from the outcome.

## **8. Reflexion versus CoALA — how do they fit together?**

This connects directly to the previous paper we studied.

| Concept           | CoALA                               | Reflexion                            |
| ----------------- | ----------------------------------- | ------------------------------------ |
| Working memory    | Current task context                | Current trial trajectory             |
| Episodic memory   | Historical experiences              | Stored self-reflections              |
| Semantic memory   | Generalized knowledge               | Not a central explicit component     |
| Procedural memory | Skills and execution procedures     | Actor's action-generation capability |
| Learning          | Broad memory and capability updates | Verbal reinforcement                 |
| Main contribution | Cognitive architecture              | Learning from experience             |

**The relationship:**

CoALA explains what an agent's cognitive architecture should contain.

Reflexion explains one way an agent can learn from its experiences by generating and retaining verbal feedback.

They are complementary, not competing architectures.

## **9. Five questions to test your understanding**

**Reflexion knowledge check**

0/5

**1. Does Reflexion update the LLM's model weights after failure?**

Yes, using gradient descent

No, it stores verbal feedback in memory

It retrains the entire model



**2. Which component determines whether an agent succeeded?**

Actor

Evaluator

Self-Reflection



**3. What is the purpose of Self-Reflection?**

Execute external APIs

Generate actionable lessons from failures

Update the LLM weights



**4. Where does Reflexion store its generated lessons?**

Episodic memory buffer

LLM model weights

Only the current API response



**5. What is the most important enterprise safeguard when learning from failed trades?**

Automatically retry every failed trade

Treat every failure as counterparty fault

Validate the root cause and govern memory updates



Evaluate answers

## **10. Recommended next step**

I recommend reading these resources in this order:

1. [Original Reflexion paper — NeurIPS 2023](https://proceedings.neurips.cc/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf?utm_source=chatgpt.com#page=1). Focus on Section 3: Reflexion: Reinforcement via Verbal Reflection.
2. [Official Reflexion GitHub repository](https://github.com/noahshinn/reflexion/blob/main/README.md?plain=1\&utm_source=chatgpt.com). Look at how the authors implement persistent reflection memory and iterative trials.
3. [Paper's experimental methodology and results](https://papers.neurips.cc/paper_files/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf?utm_source=chatgpt.com#page=5). Particularly interesting is how reflections help the agent recover from earlier mistakes.

**My suggested hands-on exercise:** Build a Reflexion-enabled LangGraph agent for trade prematching, with an Actor, deterministic Evaluator, Reflection node and SQLite-backed episodic memory. Run the same trade scenario repeatedly and measure whether the number of repeated failure types decreases.

That exercise will help you understand the difference between an agent that merely retries and an agent that genuinely learns from its previous experience.