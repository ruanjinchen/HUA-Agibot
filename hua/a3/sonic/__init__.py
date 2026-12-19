"""Simulation-only adapter for AgiBot SONIC."""


def check(*, backend="sonic"):
    """Check the full model, warm up the policy and cycle the actual OP3 linkage."""
    from ..gripper import FIRM, pad_state
    from ..kitchen_eval import WARMUP
    from ..model import kitchen
    from .controller import SonicPlant

    if backend == "walk-ik":
        from ..walk_ik import WalkIK

        sim = WalkIK(kitchen(pad_model=FIRM))
    else:
        sim = SonicPlant(kitchen())
    sim.hold(WARMUP // 20, trim=False)
    sim.hold(32, grip=1)
    closed = pad_state(sim.data, "left")[1]
    sim.hold(32, grip=0)
    if closed > 0.005 or pad_state(sim.data, "left")[1] < 0.105 or sim.read()[0, 2] < 0.98:
        raise ValueError("A3 balance or OmniPicker 3 cycle check failed")
