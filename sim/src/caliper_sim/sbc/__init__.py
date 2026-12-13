"""Simulation-based calibration (SBC) of Caliper's MMM core, and the brand-shaped
calibration check on the scenario lab's worlds (D330-D349).

- `designs`: what replicates are simulated on (a synthetic design, or a lab world's).
- `exact`: exact SBC runs (the model's own prior and likelihood), resumable.
- `brand`: the brand-shaped check (lab worlds and their truth; not SBC).
- `analysis`: summaries and verdicts from either.
- `modal`: heavy batches on Modal behind the lab's budget guard.
- `commands`: what `caliper sbc` runs.
"""
