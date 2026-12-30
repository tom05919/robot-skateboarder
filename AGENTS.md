# Working on Robot Skateboarder

Read [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) before making changes. Its [session handoff](IMPLEMENTATION_PLAN.md#session-handoff) is the current state. Check the files, `git status --short --branch`, and recent commits against it. Preserve concurrent work. There is no dependency on a prior chat or another repository.

- Help the owner **learn robotics and build a working demo**. Explain the physical intuition, the control or learning concept, and how to inspect the result. Put theory next to the experiment it explains. The owner skateboards and can critique technique in slow motion.
- Keep the core deliverables in MuJoCo. Extract training references automatically from footage of skilled skaters and retarget them to the G1. The owner does not need to demonstrate the tricks. Use manual review for errors only. User uploads and coaching are reach goals. Research comparisons are optional.
- Distinguish owner decisions from suggested starting values. Choose the smallest change that proves the active milestone. State assumptions, define the check up front, run it, and report evidence and limitations. Avoid unrelated refactors and speculative infrastructure.
- The policy commands robot joints. During scored attempts only physics may move the skateboard. Keep training rewards separate from evaluation. Never count a reset into midair, a pose playback, or a partial landing as a successful full trick.
- Run training, scoring, filming and large tests on Adroit unless that is impractical ([jobs/](jobs/README.md)). Keep local runs to quick checks. The approximate Prime Intellect balance is context, not authorization to spend. Before paid work, use an explicit owner-approved cap and track actual cost. Keep credentials, downloaded datasets, checkpoints, and large recordings out of Git.
- For implementation sessions, leave reproducible commands in the README once verified. Refresh the handoff when a milestone, blocker, or decision changes. Record what ran, results, remaining uncertainty, and the next smallest useful step. A future agent should be able to resume without asking for the chat.

If asked to “start” or “continue,” use the handoff to find the next task. A request for planning or explanation alone does not start training.
