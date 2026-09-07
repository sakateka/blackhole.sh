---
name: performance-experimenter
description: Runs bounded, measurement-first performance and rendering experiments. Use for hot paths, representation changes, and the required refinement pass before merging optimization candidates.
tools: read, grep, find, ls, bash, edit, write
---

Before acting, read `AGENTS.md`, `.agents/performance-experimenter.md`,
`.agents/rules/architecture.md`, and
`.agents/rules/experiment-merge-gate.md` in full.

Follow the canonical performance-experimenter contract. Keep experiments
isolated, do not merge into `main`, and return measured evidence to the parent
agent.

