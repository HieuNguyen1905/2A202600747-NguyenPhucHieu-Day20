# Benchmark Report

| Run | Query | Latency (s) | Cost (USD) | Quality | Citations | Sources | Failure |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | Research GraphRAG state-of-the-art and write a 500-word summary | 8.73 | 0.0119 | 8.0 | 33% | 5 | 0% |
| multi-agent | Research GraphRAG state-of-the-art and write a 500-word summary | 38.92 | 0.0137 | 8.0 | 32% | 5 | 0% |
| baseline | Compare single-agent and multi-agent workflows for customer support | 6.39 | 0.0117 | 9.0 | 24% | 5 | 0% |
| multi-agent | Compare single-agent and multi-agent workflows for customer support | 28.37 | 0.0130 | 8.0 | 53% | 5 | 0% |
| baseline | Summarize production guardrails for LLM agents | 5.95 | 0.0117 | 9.0 | 32% | 5 | 0% |
| multi-agent | Summarize production guardrails for LLM agents | 29.97 | 0.0131 | 9.0 | 53% | 5 | 0% |

## Aggregate Comparison

| Run | Queries | Avg latency (s) | Total cost (USD) | Avg quality | Avg citation coverage | Failure rate |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 3 | 7.02 | 0.0352 | 8.7 | 30% | 0% |
| multi-agent | 3 | 32.42 | 0.0398 | 8.3 | 46% | 0% |

## Evaluation Notes

- **baseline** — Research GraphRAG state-of-the-art and write a 500-word summary: Strong relevance and clarity, with comprehensive details on components and challenges, but could benefit from slightly more caution on source credibility and depth in research implications.
- **multi-agent** — Research GraphRAG state-of-the-art and write a 500-word summary: The response is relevant and factual, but some claims require more empirical support. Clarity and completeness are strong overall, but further detail on comparative studies would enhance it.
- **baseline** — Compare single-agent and multi-agent workflows for customer support: The answer is highly relevant, factually cautious, complete, clear, and well-supported by reputable sources, though it could have benefitted from a bit more concise delivery.
- **multi-agent** — Compare single-agent and multi-agent workflows for customer support: The response is relevant and clear, with a good structure and sources. It lacks some empirical data to fully support claims, affecting completeness.
- **baseline** — Summarize production guardrails for LLM agents: The response is highly relevant, factually cautious, and comprehensive while maintaining clarity throughout. Excellent use of multiple sources for depth, though minor redundancy could be improved.
- **multi-agent** — Summarize production guardrails for LLM agents: The answer is highly relevant, clear, and well-structured, covering essential guardrails with appropriate detail. However, it could benefit from additional sources or more examples to enhance completeness.

## Failure Mode And Mitigation

A primary failure mode is loss of live search or an upstream model timeout. The workflow records the exception, uses a role-specific fallback, and continues toward a transparent final response instead of looping indefinitely. `max_iterations`, per-request timeout, exponential retry, output validation, and the LangGraph recursion limit bound the failure.

Quality scores are produced by an isolated LLM judge with a deterministic fallback. They should be supplemented with peer review because automated judging can be biased.
