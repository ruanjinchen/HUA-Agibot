"""AgiBot A3 089 rigid feet, serial-joint MuJoCo simulation and OP3 tools."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import gripper
from .assets import URDF_REL, assets_root, verified_gripper, verified_urdf
from .geometry import BODY, DT, SEED, SIDES, _camera
from .sonic.policy import DEFAULT, EFFORT

LINKS = (
    "pelvis_link",
    "left_wrist_yaw_Link",
    "right_wrist_yaw_Link",
    "left_ankle_roll_Link",
    "right_ankle_roll_Link",
)
# Joint-side reflected inertia from gear_sonic/utils/a3_motor_params.py
_P78 = 30.118e-6 * 20.03**2
_P93 = 138.5069e-6 * 21.906**2
_P41 = 1.359e-6 * 24.415**2
_P59 = 10.1374e-6 * 22.136**2
_P110 = 300.851e-6 * 20**2
_INERTIA = (
    ([_P93] * 3 + [_P110, _P78 * 5.333, _P78 * 1.66562]) * 2
    + [_P93, _P78 * 1.21, _P78 * 7.3]
    + [_P78, _P78, _P59, _P59, _P59, _P41, _P41] * 2
)
_FRICTION = ([0.15] * 4 + [0.25] * 2) * 2 + [0.15] * 3 + [0.1] * 14


def fixture(*, tools=True, pad_model=gripper.STANDARD):
    robot = verified_urdf()
    for mesh in robot.iter("mesh"):
        mesh.set("filename", str(URDF_REL.parent / mesh.attrib["filename"]))
    if tools:
        tool = verified_gripper()
        for side in SIDES:
            gripper.mount(robot, tool, side)
    ET.SubElement(
        ET.SubElement(robot, "mujoco"),
        "compiler",
        meshdir=str(assets_root()),
        strippath="false",
        discardvisual="false",
        fusestatic="false",
    )
    spec = mj.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
    spec.modelname = "AgiBot A3"
    spec.body(LINKS[0]).pos[:] = [0, 0, 1.065]
    for geom in spec.geoms:
        if geom.contype:
            geom.group = 3
    for a, b in (
        ("pelvis_link", "torso_Link"),
        ("left_wrist_roll_Link", LINKS[1]),
        ("right_wrist_roll_Link", LINKS[2]),
    ):
        spec.add_exclude(bodyname1=a, bodyname2=b)
    for name, inertia, friction, limit in zip(BODY, _INERTIA, _FRICTION, EFFORT, strict=True):
        joint = spec.joint(name)
        joint.armature, joint.frictionloss = inertia, friction
        spec.add_actuator(
            name=name,
            target=name,
            trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=[-limit, limit],
        )
    if tools:
        for side in SIDES:
            gripper.configure(spec, side, pad_model=pad_model)
    _camera(spec.body("head_pitch_Link"), "head", [0.12, 0, 0.03], [1, 0, -0.86], 75)
    return spec


def kitchen(seed=SEED, *, pad_model=gripper.STANDARD):
    if type(seed) is not int or seed != SEED:
        raise ValueError(f"The kitchen has a fixed seed ({SEED})")
    spec = fixture(pad_model=pad_model)
    spec.modelname = "HUA AgiBot A3 kitchen"
    pelvis = spec.body(LINKS[0])
    pelvis.pos[0] = -3
    pelvis.add_freejoint(name="floating_base")
    spec.option.timestep = DT
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.stat.extent = 6
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1440, 900
    spec.visual.map.znear = 0.002
    spec.visual.headlight.ambient[:] = [0.50, 0.49, 0.49]
    spec.visual.headlight.diffuse[:] = [0.225] * 3
    scene = Path(__file__).resolve().parent / "kitchen"
    room = mj.MjSpec.from_file(str(scene / "room.xml"))
    spec.texturedir = str(scene)
    spec.attach(room, prefix="", frame=spec.worldbody.add_frame())
    return spec.compile()


def recorded_kitchen(scene):
    """Older recordings predate the selectable OP3 contact model."""
    return kitchen(scene["seed"], pad_model=scene.get("pad_model", gripper.STANDARD))


class A3Plant:
    """Named actuation, including the two independent linear OP3 drives."""

    def __init__(self, model):
        initial = np.r_[DEFAULT, gripper.OPEN, gripper.OPEN]
        self.model, self.data = model, mj.MjData(model)
        self.record = None
        m, d = self.model, self.data
        self.pelvis = m.body(LINKS[0]).id
        names = BODY + gripper.DRIVES
        joints = [m.joint(name).id for name in names]
        self.q, self.v = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.act = [m.actuator(name).id for name in names]
        self.limits = m.actuator_ctrlrange[self.act].T.copy()
        self.root = m.joint("floating_base").dofadr[0]
        d.qpos[self.q] = initial
        # Spawn with the lowest sole tangent to the floor. No pose writes after reset.
        self.reset_height()
        mj.mj_forward(m, d)

    def reset_height(self):
        m, d = self.model, self.data
        for side in SIDES:
            for n, angle in gripper.OPEN_ANGLES.items():
                d.joint(f"{side}_op3_joint{n}").qpos[0] = angle
        mj.mj_fwdPosition(m, d)
        # Capsule end caps determine the lowest point even for tilted feet.
        soles = np.flatnonzero(
            np.isin(m.geom_bodyid, [m.body(n).id for n in LINKS[3:]])
            & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
        )
        low = (
            d.geom_xpos[soles, 2]
            - m.geom_size[soles, 0]
            - abs(d.geom_xmat[soles, 8]) * m.geom_size[soles, 1]
        )
        d.joint("floating_base").qpos[2] -= low.min()

    def sensors(self):
        m, d = self.model, self.data
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        pelvis = d.body(self.pelvis)
        velocity = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.pelvis, velocity, 1)
        return (
            pelvis.xmat.reshape(3, 3),
            velocity[3:],
            d.qvel[self.root + 3 : self.root + 6].copy(),
            d.qpos[self.q],
            d.qvel[self.v],
        )

    def transition(self, previous, current):
        d, m = self.data, self.model
        q0, p0, d0 = previous
        q1, p1, d1 = current
        for k in range(1, 20 + 1):
            q, v = d.qpos[self.q], d.qvel[self.v]
            tau = p1 * (q1 - q) - d1 * v
            before = p0 * (q0 - q) - d0 * v
            tau[15:29] = before[15:29] + (k / 20) * (tau[15:29] - before[15:29])
            d.ctrl[self.act] = np.clip(tau, *self.limits)
            mj.mj_step(m, d)
            if self.record is not None:
                self.record(d.ctrl.copy(), d.qpos.copy(), d.qvel.copy())
        if not np.isfinite(d.qpos).all() or np.any(d.warning.number):
            raise RuntimeError("unstable standing simulation")
