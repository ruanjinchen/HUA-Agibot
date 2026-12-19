"""Adapt the user-supplied OmniPicker 3 P0 linkage to MuJoCo."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .assets import GRIPPER_REL
from .geometry import _camera

# Wrist +X is the tool axis. The flange extends 10 mm behind the OP3 origin.
MOUNT = 0.058
STANDARD = "op3-v1"
FIRM = "op3-firm-v2"
OPEN = 0.020
CLOSED = 0.001  # Leave clearance for the rubber pad surfaces.
DRIVES = ("left_op3_joint1", "right_op3_joint1")
# Evaluated with the supplied LinkageKinematics.solve(0.020). Passive joints are
# initialized once. Connect constraints enforce loop closure during simulation.
OPEN_ANGLES = {
    12: 0.01129485947,
    22: -0.01131011715,
    14: 0.03839822198,
    24: -0.03840071742,
    16: -0.03840629467,
    26: -0.03840879038,
    17: 0.03848149675,
    27: 0.03848399760,
}


def mount(robot, tool, side):
    """Replace the fixed training hand, preserving the OP3 inertials and STL scales."""
    prefix = side + "_op3_"
    for tag, name in (("link", "hand_Link"), ("joint", "hand_joint")):
        robot.remove(robot.find(f"{tag}[@name='{side}_{name}']"))
    for part in deepcopy(tool):
        name = part.attrib["name"]
        # The four massless terminal frames become equality sites below.
        if name.endswith(("13", "23", "18", "28")):
            continue
        part.set("name", prefix + name)
        for link in part.findall("parent") + part.findall("child"):
            link.set("link", prefix + link.attrib["link"])
        # Intermeshing CAD parts would fight each other as convex hulls.
        # Use the housing and two opposed pad proxies for external contact.
        for collision in part.findall("collision"):
            part.remove(collision)
        for mesh in part.iter("mesh"):
            mesh.set("filename", str(GRIPPER_REL.parents[1] / mesh.attrib["filename"]))
        robot.append(part)
    joint = ET.SubElement(robot, "joint", name=prefix + "mount", type="fixed")
    ET.SubElement(
        joint, "origin", xyz=f"{MOUNT} 0 0", rpy="1.5707963267948966 0 1.5707963267948966"
    )
    ET.SubElement(joint, "parent", link=side + "_wrist_yaw_Link")
    ET.SubElement(joint, "child", link=prefix + "base_link")


def configure(spec, side, *, pad_model=STANDARD):
    if pad_model not in (STANDARD, FIRM):
        raise ValueError(f"Unknown OP3 contact model {pad_model}")
    prefix = side + "_op3_"
    base = spec.body(prefix + "base_link")
    base.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.04], size=[0.035, 0.028, 0.045], density=0, group=3
    )
    wrist = spec.body(side + "_wrist_yaw_Link")
    wrist.add_site(name=side + "_tcp", pos=[0.207, 0, 0], size=[0.002] * 3)
    _camera(wrist, side + "_wrist", [0.143, 0, 0.065], [0.064, 0, -0.065], 87)
    for digit, sign in ((1, -1), (2, 1)):

        def link(i, digit=digit):
            return spec.body(f"{prefix}link{digit}{i}")

        # Pin offsets in local body frames from the supplied 72 mm reference
        # assembly. The last two joint axes are mirrored between branches.
        for a, b, p, q in (
            (2, 4, [0.010, 0, 0], [-0.01279788, -0.00567675, 0]),
            (7, 6, [0.055, 0, 0], [0.01261872, sign * 0.01802229, 0]),
        ):
            first = link(a).add_site(name=link(a).name + "_pin", pos=p, size=[0.001] * 3)
            second = link(b).add_site(name=link(b).name + "_pin", pos=q, size=[0.001] * 3)
            spec.add_equality(
                type=mj.mjtEq.mjEQ_CONNECT,
                objtype=mj.mjtObj.mjOBJ_SITE,
                name1=first.name,
                name2=second.name,
                solref=[0.002, 1],
                solimp=[0.99, 0.999, 0.0001, 0.5, 2],
            )
        pad = link(6).add_geom(
            name=f"{side}_pad_{digit}",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[0.0165, sign * 0.048, 0],
            size=[0.0015, 0.015, 0.0175],
            density=0,
            friction=[1.5, 0.005, 0.0001],
            condim=4,
            priority=1,
            solref=[0.005, 1],
            group=3,
        )
        if pad_model == FIRM:
            # Reduce soft-contact creep under sustained torsional load.
            # Only contact impedance changes. Same patch, friction and drive limits.
            # Simulation estimate, not an identified hardware parameter.
            pad.solimp[:2] = [0.99, 0.999]
    for n in OPEN_ANGLES:
        j = spec.joint(prefix + "joint" + str(n))
        j.damping, j.armature = 0.005, 0.00001
    drive = spec.joint(prefix + "joint1")
    drive.damping, drive.armature = 5, 0.05
    # Simulation-only limits. The ROS description specifies zero effort.
    spec.add_actuator(
        name=drive.name,
        target=drive.name,
        trntype=mj.mjtTrn.mjTRN_JOINT,
        ctrllimited=True,
        ctrlrange=[-120, 120],
    )


def pad_state(data, side):
    pads = [data.geom(f"{side}_pad_{n}") for n in (1, 2)]
    a, b = (pad.xpos for pad in pads)
    return (a + b) * 0.5, max(0.0, np.linalg.norm(a - b) - 0.003)
