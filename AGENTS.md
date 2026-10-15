# Project instructions

These instructions apply to every coding agent working in this repository.

All commits MUST follow Conventional Commits (`type(scope): description`, with optional scope and `!` for breaking changes); no exceptions.

## Architecture

- Keep the program shaped around the problem: explicit data, explicit ownership,
  explicit lifetimes, and direct control flow.
- Prefer one canonical representation of each fact. Derived caches are allowed
  only when their owner, invalidation rule, and measured benefit are clear.
- Keep hot paths small and linear. Separate setup from repeated work, cold data
  from hot data, and exact work from approximations.
- A coherent change should normally land in the file that owns the behavior.
  Touching one implementation file is a desirable consequence of clear
  ownership, not a quota. Tests, documentation, generated files, and genuinely
  cross-cutting changes may require more files.
- If a small behavior change requires edits across unrelated modules, pause and
  identify the missing ownership boundary before spreading the change further.
- Do not introduce frameworks, indirection, duplicate state, or generalized
  abstractions to avoid a short direct implementation.
- Read and follow `.agents/rules/architecture.md` before architectural or
  performance-sensitive work.

## Performance experiments

- For optimization work, prefer changing how much work exists over making the
  same work marginally cheaper. Start from measurements and a representative
  workload.
- Keep experiments reversible and isolated. Use one branch per hypothesis when
  branches are in scope, and preserve promising branches for visual inspection.
- Use the `performance-experimenter` agent for representation, data-layout,
  rendering-quality, or hot-path experiments when the client supports custom
  agents. Otherwise perform the same workflow in the main agent.
- The canonical agent contract is `.agents/performance-experimenter.md`.

## Required pre-merge improvement pass

Before merging any experimental, candidate, optimization, or approximate-rendering
branch into `main`, the main agent must follow
`.agents/rules/experiment-merge-gate.md`.

In particular, it must:

1. Reproduce the candidate result against the same baseline and representative
   workload.
2. Make one bounded attempt to improve the candidate's dominant weakness. Try
   at most two simple, local hypotheses; do not build a new subsystem for this
   pass.
3. Keep a refinement only when measurements show a real improvement without an
   unacceptable tradeoff. Revert inconclusive probes.
4. Measure and validate the final combined state after the merge resolution,
   because independent approximations can compound.
5. Report baseline, candidate, final result, quality error, tests, and any
   remaining visual risk. If these cannot be measured, do not silently merge;
   state the missing evidence and ask for direction.

User instructions can explicitly waive or alter this gate.

## Verification

- For Rust changes, run `cargo fmt -- --check` and `cargo test --release` unless
  the task or environment makes either irrelevant.
- Performance claims require before/after measurements under identical settings.
- Rendering approximations require objective error metrics and visual inspection
  when the user is available to judge motion or temporal artifacts.

