"""Offline integrity checks for AgiBotTech/sonic_for_a3, revision 0311d71."""

import os
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

URDF_REL = Path("a3_description/a3_089_rigid_foot.urdf")
POLICY_REL = Path("policy/sonic/089_step136000")
CHECKPOINT = "sonic-for-a3/sonic/089_step136000"
ONNX = "model_step_136000_a3_fast.onnx"
FILES = {ONNX: "7225c52ecc8ca8866f2b0ec58d938806fe6479fc07f7df9e88d2e310bcefa5bc"}
URDF_SHA = "a85eef849d65105f5c222961589445f94b7d26e1726eba24b4781212423e441a"
MESH_SHA = "78ddfdb4d4f085e1f35a3c87cc98c13896c8631325e6c69311508196628630b3"


def assets_root():
    configured = os.environ.get("HUA_A3_ASSETS")
    if configured:
        return Path(configured).expanduser().resolve()
    package = Path(__file__).resolve().with_name("resources")
    return package if package.is_dir() else Path(__file__).resolve().parents[2]


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing A3 asset {path}. Check HUA_A3_ASSETS or docs/a3.md")
    return path.read_bytes()


def verified_policy():
    data = _read(assets_root() / POLICY_REL / ONNX)
    if sha256(data).hexdigest() != FILES[ONNX]:
        raise ValueError(f"SONIC A3-fast SHA-256 mismatch for {ONNX}")
    return data


def verified_urdf():
    path = assets_root() / URDF_REL
    raw = _read(path)
    if sha256(raw).hexdigest() != URDF_SHA:
        raise ValueError(f"A3 URDF SHA-256 mismatch for {path}")
    robot = ElementTree.fromstring(raw)
    manifest = sha256()
    for name in sorted({mesh.attrib["filename"] for mesh in robot.iter("mesh")}):
        digest = sha256(_read(path.parent / name)).hexdigest()
        manifest.update(f"{digest}  {name}\n".encode())
    if manifest.hexdigest() != MESH_SHA:
        raise ValueError("A3 mesh set SHA-256 mismatch")
    return robot


def verify_assets(*, policy=True):
    verified_urdf()
    verified_gripper()
    if policy:
        verified_policy()
    return assets_root()


GRIPPER_REL = Path("omnipicker_3_description/urdf/OP3_P0_URDF_EC.urdf")
GRIPPER_SHA = "3375be47b2c8c69ab58e4a461e4699eb71c4ba9fa7f5391bb8cdf3281c22e8c6"
GRIPPER_MESH_SHA = "65469c18cd9a6954928d82cc718e33c17026bade3fd1c97f6697659c7f83dd34"


def verified_gripper():
    raw = _read(assets_root() / GRIPPER_REL)
    if sha256(raw).hexdigest() != GRIPPER_SHA:
        raise ValueError("OmniPicker 3 URDF SHA-256 mismatch")
    tool = ElementTree.fromstring(raw)
    manifest = sha256()
    for mesh in tool.iter("mesh"):
        name = mesh.attrib["filename"].removeprefix("package://omnipicker_3_description/")
        mesh.set("filename", name)
    for name in sorted({mesh.attrib["filename"] for mesh in tool.iter("mesh")}):
        digest = sha256(_read(assets_root() / GRIPPER_REL.parents[1] / name)).hexdigest()
        manifest.update(f"{digest}  {name}\n".encode())
    if manifest.hexdigest() != GRIPPER_MESH_SHA:
        raise ValueError("OmniPicker 3 mesh set SHA-256 mismatch")
    return tool
