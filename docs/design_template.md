# System Design

## Problem

Build a research assistant that accepts a broad question, gathers current web evidence,
analyzes conflicting claims, and writes a sourced answer for technical learners.

## Why multi-agent?

Research, evidence assessment, and audience-aware writing have different success criteria. A
single-agent baseline is retained for comparison, while the multi-agent design makes handoffs,
failure location, and cost per role observable.

## Agent roles

| Agent | Responsibility | Input | Output | Failure mode |
|---|---|---|---|---|
| Supervisor | Select next worker and stop safely | Full shared state | `next_route` | Stops or routes to Writer fallback |
| Researcher | Search and normalize evidence | Query, source limit | Sources, research notes | Adds cautionary notes and continues |
| Analyst | Compare claims and evidence strength | Research notes | Analysis and answer outline | Reuses research notes |
| Writer | Produce the audience-aware final answer | Notes, analysis, sources | Cited final answer | Returns transparent failure response |
| Critic | Optional fact/citation review | Final answer | Review findings | Records error without blocking core flow |

## Shared state

- `request`: validated query, audience, and source limit.
- `iteration`, `route_history`, `next_route`: explain and bound routing.
- `sources`, `research_notes`, `analysis_notes`, `final_answer`: explicit handoff artifacts.
- `agent_results`, `trace`, `errors`: debugging and review evidence.
- `input_tokens`, `output_tokens`, `estimated_cost_usd`, `web_search_calls`: benchmark data.
- `completed`: terminal status used by evaluation.

## Routing policy

```text
START -> Supervisor
Supervisor -> Researcher  when research notes are missing
Supervisor -> Analyst     when analysis is missing
Supervisor -> Writer      when evidence and analysis are ready
Supervisor -> END         when a final answer exists
Worker -> Supervisor      after every worker execution
```

At the iteration limit, the Supervisor routes directly to Writer when any usable notes exist;
otherwise it stops with an explicit error.

## Guardrails

- Max iterations: `MAX_ITERATIONS`, plus LangGraph recursion limit.
- Timeout: OpenAI request timeout and workflow deadline checks between nodes.
- Retry: exponential backoff in `LLMClient`.
- Fallback: role-specific state recovery in `MultiAgentWorkflow`.
- Validation: Pydantic input/state schemas and non-empty agent output checks.

## Benchmark plan

Use the three queries in `configs/lab_default.yaml`. Run both modes on every query and measure
wall-clock latency, model/tool cost estimate, token usage, source count, citation coverage,
failure rate, and quality from an isolated 0-10 LLM judge. Export a JSON trace for every run and
aggregate results in `reports/benchmark_report.md`.
