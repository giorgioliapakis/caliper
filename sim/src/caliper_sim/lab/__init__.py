"""The scenario lab: the measurement loop at scale, scored against truth (brief 7.6, D210-).

One *world unit* is one simulated brand run through everything Caliper can do
for it today, scored against the world's truth:

1. draw a world (`caliper_sim.worlds.sample`, optionally an off-model variant);
2. export it through the input data contract, validate and load it;
3. screen it (the Robyn-style screen, `caliper.screen`);
4. fit the Rust core MMM (`caliper fit`'s engine), recording convergence;
5. design, run and read out geo experiments (`caliper.geo`, TBR / classic TBR /
   trimmed match) under every experiment programme of the grid: none, one or
   three tests; big or small channels; clean, leaky or contaminated; well or
   under powered;
6. combine each programme's results with the MMM (pooled arms) and with the
   screen (Robyn's lift calibration);
7. score every arm and programme: ROI error, interval coverage, decisions,
   ranking, type S / type M errors, and the value of the experiments.

Arms that need code still being built (calibrated priors refit through the
core, a count likelihood) are declared in `arms.PENDING` and reported as
pending in the atlas, never imitated.

    from caliper_sim.lab import grid, loop
    task = grid.tasks("dev", per_cell=1)[0]
    record = loop.run_world(task, settings.DEFAULT)

`caliper lab` drives batches (locally or on Modal, behind a budget guard),
stores records content-addressed so runs resume, and builds the atlas in
`bench/atlas/`.
"""

LAB_VERSION = "2"
