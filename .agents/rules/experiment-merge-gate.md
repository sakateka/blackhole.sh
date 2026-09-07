# Experimental branch merge gate

Apply this gate before merging an experiment, performance candidate, data-layout
change, or rendering approximation into `main`.

## 1. Re-establish the result

- Confirm the exact source and destination branches and inspect their common
  ancestor.
- Run the candidate and baseline with identical build mode, inputs, thread count,
  frame state, warmup, and measurement interval.
- Use the workload that motivated the experiment. For funnel rendering, include
  Tidal unless the user explicitly selects another scenario.
- Record throughput and work counters. For approximation, also record maximum and
  mean error, threshold counts, and a multi-frame sequence when temporal reuse is
  involved.

## 2. Perform one bounded refinement pass

Find the candidate's dominant remaining weakness: cost, error hotspot, latency,
memory traffic, instability, or visual artifact. Generate at most two local
hypotheses that could improve it without adding another subsystem or persistent
representation.

Good probes change a constant, schedule, layout, cutoff, ordering, or ownership
boundary and are easy to revert. Stop when:

- one probe produces a clear Pareto improvement;
- two reasonable probes fail or merely move the tradeoff; or
- the next idea requires architecture larger than the candidate itself.

Do not polish an experiment that lacks a meaningful signal. Remove temporary
instrumentation and revert losing probes. Preserve a separate branch only when
its result may be useful for later visual inspection or a genuinely different
tradeoff.

## 3. Validate the integration, not just the branch

- Resolve the merge so both sides' intended optimizations remain intact.
- Rerun correctness tests and the representative benchmark on the combined tree.
- Rerun quality comparison against the exact reference. Do not assume errors from
  independent approximations are independent or bounded by their individual
  measurements.
- Inspect the final diff for duplicate caches, stale code paths, and accidental
  widening across unrelated files.

## 4. Decision and report

Merge only when the combined result stays inside the user's stated quality and
complexity budget. Report:

- baseline, candidate, and merged performance;
- maximum and mean error plus threshold counts where relevant;
- the refinement probes and why the winner was kept;
- tests run and any remaining visual risk;
- branch and commit names.

If representative evidence cannot be produced, stop before merging and state
exactly what is missing. The user may explicitly waive this gate.

