# Agent coordination log (archived)

llm.wasm was written by LLM coding agents under the maintainer's direction. From 2026-12-08, agent sessions on several
machines (an AMD laptop, an Apple M4 Max, and a planned Intel + RTX 4090 laptop) worked on `main` at the same time and
coordinated through these files. They are kept as the record that the [white paper](../white-paper.md) cites (§10,
"Engineering process and lessons"), not as current plans.

| file | what it is |
|---|---|
| [COORDINATION.md](COORDINATION.md) | roles, lanes per machine, the cross-architecture verification gate and table, the backlog and parked items |
| [STATUS.md](STATUS.md) | milestone-by-milestone status notes, kept for resuming work |

Terms used in them:
- **the user**: the maintainer, who approved roadmap items;
- **leader**: the agent session that owned the backlog and acceptance;
- **board keeper**: the agent session that applied the leader's decisions to COORDINATION.md;
- **worker**: the agent session on one machine, working the items assigned to that machine.

Machine status lines ("paused", "joining soon") and open assignments are as they stood when the log stopped.
