# Architecture conventions

## Shape the program around the data

Model the actual problem directly. Make the important state, transformations,
ownership, and lifetime visible in code. Prefer a straightforward data pipeline
over a graph of objects that hide mutation and control flow.

- Keep one authoritative representation of each fact.
- Treat caches, indexes, lookup tables, masks, and packed forms as derived data.
  Give each one an explicit owner and invalidation rule.
- Build derived data at a natural phase boundary, then consume it directly.
- Keep allocation and setup out of repeated loops when lifetimes permit reuse.
- Lay out hot data for the loop that consumes it; split cold fields away when
  doing so measurably reduces traffic.
- Prefer simple bulk passes over callbacks, message chains, and tiny object
  methods in hot code.

## Ownership should localize changes

A module should own a coherent part of the problem, including its state and the
operations that preserve that state's invariants. A normal feature or fix should
therefore usually change one implementation file.

This is a diagnostic, not a hard file-count rule. A change may also need focused
tests, documentation, fixtures, generated outputs, or a real interface update.
Do not contort code or combine unrelated responsibilities merely to satisfy a
one-file target.

When a small behavior change fans out across unrelated implementation files:

1. Identify which module should own the decision.
2. Move the decision and its invariants to that owner if this simplifies the
   current task, rather than adding another coordination layer.
3. Pass plain data across the boundary.
4. If no clear owner exists, explain the architectural problem before proceeding.

## Keep abstractions earned and concrete

- Add an abstraction after two concrete uses demonstrate the same invariant, not
  in anticipation of possible reuse.
- Prefer named domain data and plain functions to generic managers, services,
  registries, event buses, and policy layers.
- Do not preserve multiple representations merely because each makes one caller
  convenient. Convert at a phase boundary or change the caller's data access.
- Keep dependencies one-directional. Lower-level code should not call back into
  orchestration code to complete routine work.
- Make exceptional slow paths explicit instead of burdening the common path.

## Correctness and performance

- Write invariants next to the data or transformation that enforces them.
- Measure before changing a hot path. Count work and bytes moved, not only wall
  time.
- A large speedup normally comes from deleting work, reducing frequency,
  changing representation, or moving work out of the repeated path.
- Reject complexity whose measured gain is only noise or a small percentage
  unless the user explicitly wants that tradeoff.
- Approximation is a product decision: record its error distribution and inspect
  temporal behavior, not only a single still frame.

