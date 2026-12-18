"""Deterministic A3 exercise using only public five-point references."""

import json

from ..action import canonical

TASK = "Walk forward, raise the left wrist, close and reopen the left OmniPicker 3, then lower the wrist."


class A3Demo:
    display_name = "AgiBot A3 · offline motion demo"
    recorded = True
    steps = ("advance", "reach", "close", "open", "lower", "finish")

    def respond(self, request):
        obs = json.loads(request.payload)["observation"]
        version = obs["state_version"]
        step = self.steps[version - 1]
        action = {"type": "finish", "state_version": version}
        if step != "finish":
            points = obs["reference"]
            action.update(
                type="five_point", duration_s=0.6, support="both", grip=int(step == "close")
            )
            if step == "advance":
                for pose in points.values():
                    pose[0] += 0.60
                action.update(support="alternate", duration_s=2.0)
            elif step == "reach":
                points["left_wrist"] = [0.30, 0.28, 1.15, 0, 5, 0]
                action["duration_s"] = 2.0
            elif step == "lower":
                points["left_wrist"] = [0.035, 0.274, 0.883, 14.74, 62.3, 12.55]
                action["duration_s"] = 2.0
            action.update(points)
        return canonical({"action": action, "evidence": "Offline A3 exercise", "progress": step})


class OfflineChat(A3Demo):
    """Run the exercise only on an explicit demo request in a new world."""

    def respond(self, request):
        payload = json.loads(request.payload)
        version = payload["observation"]["state_version"]
        if (
            payload["task"].strip().casefold() not in ("demo", "演示")
            or version >= len(self.steps)
            or any(h["result"] != "accepted" for h in payload["history"])
        ):
            return canonical(
                {
                    "action": {
                        "type": "finish" if version == len(self.steps) else "abort",
                        "state_version": version,
                    },
                    "evidence": "Offline A3 exercise",
                    "progress": "Reset to repeat the exercise. 重置场景后发送“演示”。",
                }
            )
        return super().respond(request)
