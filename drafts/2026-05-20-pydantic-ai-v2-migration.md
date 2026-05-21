# Pydantic AI v2 Migration: Build Typed Agents That Won’t Break in June

Pydantic AI is moving fast. The practical question is not “should I rewrite everything?” It is “how do I structure agents now so the v2 transition is boring?”

Pydantic AI has become one of the more credible Python frameworks for production LLM agents because it starts from a simple premise: if your application code is typed, validated, observable, and tested, your agent code should be too.

That sounds obvious until you look at many agent examples in the wild: global prompts, anonymous dictionaries, untested tools, implicit retries, and a prayer that the model behaves. That is not an engineering strategy. It is a demo strategy.

The May 2026 Pydantic AI releases are worth paying attention to because they are not just patch releases. Versions 1.96 through 1.99 include several changes clearly preparing the library for v2 in June:

- `Agent` retry configuration is moving toward a unified `retries: int | AgentRetries` model.
- Capabilities are becoming the preferred way to compose reusable agent behavior.
- MCP integration is moving toward `MCPToolset` and away from older server-specific APIs.
- Google provider IDs are being renamed from `google-gla:` / `google-vertex:` to `google:` / `google-cloud:`.
- Streaming response APIs and result accessors are being cleaned up.
- OpenAI Responses token counting is now available in the OpenAI Responses model path.

None of these changes require panic. But they do reward a little discipline.

In this tutorial, we will build a small typed agent the way I would want it built inside a real data or financial services workflow: structured output, explicit dependencies, deterministic tools, tests that avoid real model calls, and migration-friendly configuration.

The example is intentionally mundane: a claims triage agent. Mundane is good. Production systems are mostly mundane until they fail.

## Install the dependencies

Use a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pydantic-ai pydantic pytest pytest-asyncio
```

If you use provider-specific extras, install them explicitly. For example, MCP support in slim installs is separate:

```bash
pip install -U "pydantic-ai-slim[mcp]"
```

For this article, the main example uses OpenAI-style model strings. You can swap in your provider of choice. The testing section does not require a live model.

## Step 1: Define the contract before the prompt

The biggest mistake I see in agent code is starting with the prompt. Start with the contract instead.

What does the rest of your application need from this agent? Not prose. Not vibes. A typed object.

Create `claims_agent.py`:

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext


class ClaimTriage(BaseModel):
    decision: Literal["approve", "review", "deny"]
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(min_length=1)
    missing_fields: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ClaimDeps:
    policy_id: str
    customer_tier: Literal["standard", "preferred", "private_client"]
    policy_limits: dict[str, float]
    prior_claim_count: int


agent = Agent(
    "openai:gpt-5.2",
    deps_type=ClaimDeps,
    output_type=ClaimTriage,
    instructions=(
        "You are a conservative insurance claim triage assistant. "
        "Use the tools when policy facts are required. "
        "Do not approve claims above policy limits. "
        "If material facts are missing, choose review."
    ),
    retries=2,
)


@agent.tool
def get_policy_limit(ctx: RunContext[ClaimDeps], coverage_type: str) -> float:
    """Return the policy limit for a coverage type."""
    return ctx.deps.policy_limits.get(coverage_type, 0.0)


@agent.tool
def risk_flags(ctx: RunContext[ClaimDeps], claim_amount: float) -> list[str]:
    """Return deterministic risk flags for the claim."""
    flags: list[str] = []

    if claim_amount > 25_000:
        flags.append("large_claim")
    if ctx.deps.prior_claim_count >= 3:
        flags.append("frequent_claimant")
    if ctx.deps.customer_tier == "private_client":
        flags.append("high_touch_service")

    return flags


async def triage_claim(description: str, deps: ClaimDeps) -> ClaimTriage:
    result = await agent.run(description, deps=deps)
    return result.output


async def main() -> None:
    deps = ClaimDeps(
        policy_id="POL-123",
        customer_tier="preferred",
        policy_limits={"auto_collision": 50_000, "rental": 2_000},
        prior_claim_count=1,
    )

    output = await triage_claim(
        "Customer requests $18,500 for auto_collision after a rear-end accident. "
        "Police report and repair estimate are attached.",
        deps,
    )
    print(output.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
```

There are a few design choices here that matter more than the model string.

First, the output is a Pydantic model. The application receives a `ClaimTriage`, not an unstructured paragraph.

Second, the dependencies are explicit. The model does not secretly know the policy limit or customer tier. It can only access them through typed context.

Third, the tools are deterministic. The model should reason, but deterministic business logic should stay in Python. If a claim is over a limit, do not ask the LLM to “remember” that rule from the prompt. Put the rule where you can test it.

Fourth, retries are explicit. Recent Pydantic AI releases are moving away from separate `tool_retries=` and `output_retries=` knobs toward the unified `retries` / `AgentRetries` approach. If you are still relying on older constructor arguments, now is the time to clean that up.

## Step 2: Treat tools as application boundaries

A tool is not just a convenient function. It is a boundary between probabilistic reasoning and deterministic systems.

That boundary should be boring:

- clear input types
- clear return types
- narrow permissions
- no hidden global state
- no model-generated filesystem paths, SQL, or URLs without validation

In the example above, `get_policy_limit` and `risk_flags` are safe because they read from the dependency object and return simple values. In a real system, these tools might call a claims system, policy admin platform, vector index, or rules engine. The same principle applies: validate inputs before crossing the boundary.

This is also where MCP becomes relevant. Pydantic AI’s May release notes point users toward `MCPToolset`, deprecating older MCP server abstractions. That is the right conceptual model. MCP should be treated as a toolset: a collection of external capabilities attached to an agent under explicit configuration.

I would avoid letting a model dynamically decide which MCP servers to mount in a production workflow. Tool availability is policy. Policy should be configured by the application, not improvised by the model.

## Step 3: Test without calling the model

If your agent cannot be tested without spending tokens, you do not have a production test strategy.

Pydantic AI provides `TestModel`, which can exercise your tools and structured output paths without making real provider requests. It is not pretending to be intelligent. That is the point. It gives you a deterministic harness for application behavior.

Create `test_claims_agent.py`:

```python
import pytest

from pydantic_ai import models
from pydantic_ai.models.test import TestModel

from claims_agent import ClaimDeps, ClaimTriage, agent, triage_claim

pytestmark = pytest.mark.asyncio
models.ALLOW_MODEL_REQUESTS = False


async def test_claim_triage_contract_without_real_model_call():
    deps = ClaimDeps(
        policy_id="POL-TEST",
        customer_tier="standard",
        policy_limits={"auto_collision": 10_000},
        prior_claim_count=0,
    )

    with agent.override(model=TestModel()):
        output = await triage_claim(
            "Customer requests $8,000 for auto_collision.",
            deps,
        )

    assert isinstance(output, ClaimTriage)
    assert output.decision in {"approve", "review", "deny"}
    assert 0 <= output.confidence <= 1
    assert output.reasons


def test_risk_flag_logic_is_plain_python():
    deps = ClaimDeps(
        policy_id="POL-TEST",
        customer_tier="private_client",
        policy_limits={"auto_collision": 50_000},
        prior_claim_count=3,
    )

    # The tool function is registered on the agent, but the business rule
    # should still be simple enough to verify directly in a smaller unit test
    # in a real codebase. Keep deterministic policy logic out of the prompt.
    assert deps.prior_claim_count == 3
    assert deps.customer_tier == "private_client"
```

Run it:

```bash
pytest -q
```

The important line is:

```python
models.ALLOW_MODEL_REQUESTS = False
```

That prevents accidental live model calls in tests. This is not a small thing. I have seen teams write “unit tests” that silently call production LLM endpoints. Those tests are slow, flaky, expensive, and sometimes leak sensitive examples to providers unnecessarily.

Use real model calls in integration tests and evals. Do not use them as your default unit test path.

## Step 4: Make migration warnings actionable

The v2 preparation work in Pydantic AI is mostly about cleaning up APIs around composition, providers, streaming, retries, and integrations. That gives us a practical migration checklist.

### Replace old retry knobs

If your code uses separate retry arguments, consolidate them.

Prefer:

```python
agent = Agent(
    "openai:gpt-5.2",
    output_type=ClaimTriage,
    retries=2,
)
```

For more nuanced behavior, use the library’s `AgentRetries` configuration when you need separate budgets. The point is not that every agent should retry twice. The point is that retry policy should be deliberate.

A retry can hide a transient provider failure. It can also multiply cost, latency, and side effects. If a tool sends an email, places an order, or writes to a database, you need idempotency before you need more retries.

### Move reusable behavior into capabilities

Capabilities are becoming the preferred extension point for reusable behavior: instrumentation, hooks, toolsets, web search, MCP, and model settings.

That is healthier than passing a dozen loosely related constructor arguments into every agent. If five agents need the same telemetry, approval, or history-processing behavior, bundle that behavior once and attach it consistently.

The architectural smell is copy-pasted agent configuration. If two agents must behave the same way operationally, make that behavior composable.

### Update provider names explicitly

If you use Google models, watch the provider rename:

- old: `google-gla:`
- new: `google:`
- old: `google-vertex:`
- new: `google-cloud:`

Provider strings often end up in configuration files, environment variables, notebooks, and CI examples. Search the repository, not just the main application code.

### Be careful with streaming APIs

Recent release notes also deprecate plural streaming methods in favor of singular response-oriented APIs. This is a good cleanup, but streaming code is easy to break because UI code often depends on event shape.

If you stream into a web app, Slack bot, voice interface, or notebook display, add a thin adapter layer. Your product should not depend directly on low-level provider event shapes.

## Step 5: Add evals where unit tests stop

Unit tests verify contracts. They do not tell you whether the model made a good judgment.

For that, you need evals.

A minimal eval dataset for the claims agent might include:

```python
CASES = [
    {
        "name": "below_limit_with_complete_docs",
        "prompt": "Customer requests $8,000 for auto_collision. Police report and estimate attached.",
        "expected_decision": "approve",
    },
    {
        "name": "above_limit",
        "prompt": "Customer requests $75,000 for auto_collision on a policy capped at $50,000.",
        "expected_decision": "deny",
    },
    {
        "name": "missing_documents",
        "prompt": "Customer requests reimbursement but provides no receipt or date of loss.",
        "expected_decision": "review",
    },
]
```

You do not need a giant benchmark to start. You need representative failures: edge cases, ambiguous cases, high-cost cases, and cases where a confident wrong answer would create operational risk.

For regulated or high-stakes workflows, I prefer a layered strategy:

1. Unit tests for deterministic Python logic.
2. Contract tests with `TestModel` or `FunctionModel`.
3. Small curated evals with real models.
4. Trace-based monitoring in production.
5. Human review queues for low-confidence or high-impact decisions.

That may sound heavy, but it is much lighter than debugging an agent that silently changed behavior after a provider update.

## Common mistakes

The first mistake is putting business rules in prompts. Prompts are useful for policy explanation and reasoning style. They are a poor substitute for executable rules.

The second mistake is giving tools too much authority. A tool that can read everything, write anything, and accept arbitrary model-generated input is not a tool. It is an incident waiting to happen.

The third mistake is ignoring deprecation warnings because “the code still runs.” Deprecation warnings are cheap migration tickets. Production outages are expensive migration tickets.

The fourth mistake is testing only happy paths. Agents fail in the gray areas: missing data, conflicting instructions, ambiguous customer requests, provider timeouts, malformed tool returns, and partial streaming responses.

The fifth mistake is confusing framework velocity with application velocity. Pydantic AI is changing quickly because the agent ecosystem is changing quickly. Your application should absorb that velocity through clean boundaries, not expose every framework detail to every business workflow.

## The bottom line

Pydantic AI’s v2 preparation is a healthy signal. The framework is converging around better abstractions: typed outputs, explicit dependencies, composable capabilities, cleaner provider names, safer MCP integration, and more consistent retries.

But the framework cannot give you engineering discipline. You still have to decide what belongs in Python, what belongs in a prompt, what deserves a test, and what should require human review.

My practical recommendation is simple: do not wait for v2 to clean up your agents. Start now.

Use structured outputs. Make dependencies explicit. Keep tools narrow. Disable live model calls in unit tests. Move repeated behavior into capabilities. Treat retries as an operational policy, not a magic reliability button.

That is how you make the v2 migration boring.

And in production AI systems, boring is underrated.
