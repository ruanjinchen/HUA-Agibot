"""Local, task-specific visual policy for the fixed S1-A-T5 kitchen.

The route and grasp style are calibrated for this kitchen and A3's left OP3.
All runtime measurements come from public requests. No simulator handles.
"""

import json
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from ..action import canonical
from .continuous import segment
from .kitchen_eval import TASK
from .profile import STAND_Z


class LostTarget(ValueError):
    """Stop instead of continuing an unconfirmed grasp or placement."""


def _require(ok, message):
    if not ok:
        raise LostTarget(message)


def _sightline(request, obs, *, blue=False):
    """Find the can or the upper shelf's blue bottle in a calibrated head image."""
    index = next(i for i, c in enumerate(obs["cameras"]) if c["name"] == "head")
    camera = obs["cameras"][index]
    with Image.open(BytesIO(request.rgb[index])) as image:
        red, green, cyan = np.asarray(image.convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    mask = (
        (cyan > 70) & (cyan > 1.4 * green) & (cyan > 2 * red)
        if blue
        else (red > 70) & (red > 2 * green) & (red > 2 * cyan)
    )
    labels, _ = label(mask)
    sizes = np.bincount(labels.ravel())
    candidates = []
    for i, (ys, xs) in enumerate(find_objects(labels), 1):
        h, w = ys.stop - ys.start, xs.stop - xs.start
        # Ignore distant kitchen appliances and the thin orange table marking.
        if ys.start < 80 or sizes[i] < max(40, 0.22 * w * h) or w > 1.8 * h:
            continue
        candidates.append((sizes[i], (xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2))
    _require(candidates, "没有看清上层蓝瓶" if blue else "没有看清红罐")
    _, u, v = max(candidates)
    t = np.asarray(camera["T_base_at_obs_camera"])
    ray = t[:3, :3] @ np.linalg.solve(camera["K"], [u, v, 1])
    # This policy walks without turning. Each image has a different reference origin.
    x, y, yaw = obs["frame_in_start_xy_yaw_deg"]
    _require(abs(yaw) < 0.01, "参考航向偏离标定路线")
    return t[:3, 3] + [x, y, 0], ray / np.linalg.norm(ray)


def _triangulate(rays):
    """Least-squares point closest to all viewing rays in the initial ground frame."""
    projections = [np.eye(3) - np.outer(d, d) for _, d in rays]
    lhs = sum(projections)
    _require(np.linalg.cond(lhs) < 500, "视差太小，无法定位")
    point = np.linalg.solve(lhs, sum(q @ o for q, (o, _) in zip(projections, rays, strict=True)))
    for q, (o, d) in zip(projections, rays, strict=True):
        _require(
            (point - o) @ d > 0 and np.linalg.norm(q @ (point - o)) < 0.025, "多视角定位不一致"
        )
    return point


def _walk(obs, x, y):
    action = json.loads(segment(obs, [x, y]))["action"]
    action["grip"] = obs["grip"]
    return action


def _reach(obs, xyz, pitch, duration, *, grip=None, height=None):
    poses = obs["reference"]
    poses["left_wrist"] = [*xyz, 0, pitch, 0]
    if height is not None:
        poses["pelvis"][2] = height
    return dict(
        type="five_point",
        support="both",
        state_version=obs["state_version"],
        duration_s=duration,
        grip=obs["grip"] if grip is None else grip,
        **poses,
    )


class KitchenTransfer:
    """A closed-loop baseline, not a language model or a recording."""

    display_name = "A3 · 本地视觉搬罐"
    budget = 15

    def __init__(self):
        self.can_views = []
        self.bottle_views = []
        self.pick = None
        self.drop = None

    def respond(self, request):
        data = json.loads(request.payload)
        obs = data["observation"]
        version = obs["state_version"]
        try:
            _require(data["task"] == TASK, "仅支持原始厨房搬罐任务")
            _require(
                not data["history"] or data["history"][-1]["result"] == "accepted",
                "上一动作未执行，停止搬运",
            )
            action, progress = self._next(request, obs, version)
        except LostTarget as exc:
            action = {"type": "abort", "state_version": version}
            progress = str(exc)
        evidence = (
            f"左夹爪开度 {obs['left_jaw_width'] * 1000:.1f} mm，夹持中心 {obs['left_tcp_xyz']} m"
        )
        return canonical({"action": action, "progress": progress, "evidence": evidence})

    def _next(self, request, obs, n):
        width = obs["left_jaw_width"]
        tcp = np.asarray(obs["left_tcp_xyz"])
        origin = np.array([*obs["frame_in_start_xy_yaw_deg"][:2], 0])
        if 7 <= n <= 13:
            _require(obs["grip"] and 0.05 < width < 0.07, "夹持宽度异常，停止搬运")
        else:
            _require(not obs["grip"] and width > 0.105, "夹爪未张开")
        if n == 1:
            return _walk(obs, 2.49, 0), "沿厨房通道接近餐桌"
        if 2 <= n <= 4:
            self.can_views.append(_sightline(request, obs))
            if n == 2:
                return _walk(obs, 0.45, 0), "看到红罐，向前移动以获得视差"
            x, y, z = _triangulate(self.can_views) - origin
            _require(0.9 < z < 1.04 and 0.08 < y < 0.3, "红罐超出抓取区域")
            if n == 3:
                step = round(float(x) - 0.44, 2)
                _require(0.1 <= step <= 0.3, "餐桌距离超出接近范围")
                return _walk(obs, step, 0), f"红罐在前方 {x:.2f} m，调整站位"
            # Quantize noisy visual estimates to centimetres; use the open pad offset.
            self.pick = (
                round(float(x) - obs["left_tcp_offset"][0], 2),
                round(float(y), 2),
                round(float(z) + 0.02, 2),
            )
            px, py, pz = self.pick
            _require(0.16 <= px <= 0.32, "目标不在手腕可达范围")
            return _reach(
                obs, (px, py, round(pz + 0.11, 2)), 25, 1.5, height=0.97
            ), "抬高夹爪越过桌沿，降低骨盆"
        if n == 5:
            _require(self.pick is not None and tcp[2] > self.pick[2] + 0.03, "未达到预抓取高度")
            return _reach(obs, self.pick, 0, 1.5), "转平夹爪，下降到罐身两侧"
        if n == 6:
            _require(self.pick is not None, "缺少抓取目标")
            o, d = _sightline(request, obs)
            _require(d[2] < -0.1, "无法确认夹持位置")
            center = o + d * ((self.pick[2] - 0.02 - o[2]) / d[2]) - origin
            _require(
                np.linalg.norm(center[:2] - tcp[:2]) < 0.018 and abs(tcp[2] - self.pick[2]) < 0.02,
                "夹爪没有对准红罐",
            )
            return _reach(obs, self.pick, 0, 0.4, grip=1), "确认红罐居中，闭合左夹爪"
        if n == 7:
            _require(self.pick is not None, "缺少抓取目标")
            return _reach(obs, (*self.pick[:2], 1.19), 0, 1.4, height=STAND_Z), "抬罐离桌，恢复站姿"
        if n in (8, 9):
            _require(tcp[2] > 1.1, "夹爪高度不足，停止侧移")
            return _walk(obs, 0, -1.15 if n == 8 else -1.13), "保持夹持，向右侧移至置物架通道"
        if n in (10, 11):
            self.bottle_views.append(_sightline(request, obs, blue=True))
            if n == 10:
                return _walk(obs, 0.60, 0), "看到上层蓝瓶，靠近置物架"
            x, y, z = _triangulate(self.bottle_views) - origin
            _require(0.42 < x < 0.65 and 0.42 < y < 0.65 and 1.1 < z < 1.21, "无法确认上层放置区域")
            # Place beside the bottle, allowing for the pad travel during release.
            self.drop = (
                round(float(x) - 0.215, 2),
                round(float(y) - 0.34, 2),
                round(float(z) - 0.01, 3),
            )
            return _reach(obs, (*self.drop[:2], 1.18), 1, 1.8), "移到蓝瓶右边的空位上方"
        _require(self.drop is not None, "缺少放置目标")
        x, y, z = self.drop
        if n == 12:
            return _reach(obs, self.drop, 1, 0.9), "缓慢下放到上层板面附近"
        if n == 13:
            _require(np.linalg.norm(tcp - [x + 0.225, y, z]) < 0.025, "夹爪尚未到达放置点")
            return _reach(
                obs, (x, y, round(z + 0.001, 3)), 2, 0.45, grip=0
            ), "微调腕部俯仰，张开夹爪"
        if n == 14:
            return _reach(obs, (round(x - 0.16, 2), y, 1.21), 1, 2.4), "夹爪已打开，后撤并检查红罐"
        _require(n == 15, "超出任务阶段")
        o, d = _sightline(request, obs)
        _require(d[2] < -0.1 and tcp[0] < x + 0.12, "夹爪尚未撤离")
        seen = o + d * ((z - 0.02 - o[2]) / d[2]) - origin
        _require(np.linalg.norm(seen[:2] - [x + 0.215, y]) < 0.045, "红罐未出现在预期区域")
        return {"type": "finish", "state_version": n}, "红罐位于上层目标区域，等待独立物理验收"
