# 智元 AgiBot A3 的 HUA 实验

[English](README.md) · [Mac 使用说明](MAC_HANDOFF.md) · [机器人与夹爪](docs/a3.md) · [SONIC](docs/sonic.md) · [模型接口](docs/protocol.md)

A3 在 MuJoCo 厨房里接收骨盆、双腕和双踝五个位姿目标，由 SONIC A3-fast 控制全身。两腕都装有 OmniPicker 3，当前动作协议控制左夹爪开合，右夹爪保持张开。

## 从新场景开始独立实验

进入项目根目录。已有虚拟环境时直接运行下面两行。第一次安装请看 [Mac 使用说明](MAC_HANDOFF.md)。

```sh
source .venv/bin/activate
python -m hua.a3 run --codex --limit 3 --viewer --viewer-port 0
```

浏览器打开后点「开始」连续运行，也可点「单步」逐轮查看。每轮把当前头部、左腕和侧面 RGB 图，任务、相机标定、本体状态和近期历史发给已登录的 Codex 在线模型 GPT-6.2 Sol。模型返回新动作，仿真执行后再观察。每次请求均消耗账户额度，动作被拒也计入 3 次上限。去掉 `--viewer --viewer-port 0` 后，命令会直接开始。

默认任务是将餐桌上的饮料罐搬到置物架上层。3 次用于检查模型是否能根据新画面和执行结果继续决策。实验目录位于 `runs/`。查看 `summary.json` 中的请求数和停止原因，查看 `verification.json` 中独立计算的物理结果。只有 `placement_complete` 为真才表示完成上架。

## 其他入口

| 目标 | 命令 |
| --- | --- |
| 检查本地模型、策略和平衡 | `python -m hua.a3 check` |
| [手动控制 A3](docs/skydive.md) | `python -m hua.a3 skydive` |
| 本地行走、抬腕和夹爪开合测试 | `python -m hua.a3 demo --viewer` |
| 全自动离线验证 | `bash tools/check_a3_offline.sh` |
| 查看五点动作格式 | `python -m hua schema a3` |

离线测试无需联网，也不考核搬罐。仿真使用串联关节模型和近似夹爪接触参数，仅供仿真研究。详情见[资源及授权说明](NOTICE.md)。

## 选择 Codex 模型和速度

`run` 和 `chat` 都支持这些选项。默认使用 `gpt-6.2-sol` 和 `high`。想缩短每轮等待时间，可以先试低推理强度。

```sh
.venv/bin/python -m hua.a3 chat --codex --effort low --limit 10 --viewer-port 0
```

- 用 `--model` 指定完整的 Codex 模型 ID，例如 `--model gpt-6.3-astra`。没有固定型号列表。所选模型需支持图像输入和结构化输出，并对当前账户开放。`--astra`、`--astra-model` 仍分别作为 `--codex`、`--model` 的别名。
- `--effort` 支持 `low`、`medium`、`high`、`xhigh`、`max`。复杂操作可尝试调高推理强度。
- 加上 `--fast` 可单独请求 [Codex Fast 模式](https://developers.openai.com/codex/speed/)，可能增加额度消耗。请求上限仍由 `--limit` 决定。以上选项仅对本次启动有效。

## 边走边规划

```sh
.venv/bin/python -m hua.a3 chat --codex --model gpt-6.2-sol --effort low --rtc --limit 40 --viewer-port 0
```

关闭「只执行一轮」，发送中文目标。适合在仿真中连续走向较远的目标。开启 `--rtc` 后，每段符合条件的行走轨迹执行到 20% 的第一个控制帧时，系统会采集三路新画面，异步请求下一段位移。模型以当前段的计划终点为原点。A3 在推理期间继续走完当前段，并保留原有的步态稳定时间。到达时根据实测偏差检查下一段，若回复尚未返回，机器人会停下等待。

预规划只用于张开左夹爪、保持朝向和上肢相对姿态的平移。转向、操作物体、确认完成仍基于停稳后的观测。实测骨盆水平偏差在 4 厘米以内时交给步态反馈。超过 4 厘米且不超过 55 厘米时，以实测位置为新起点，重新计算到下一目标的位移，单段上限为 2.5 米。超过补偿范围、修正方向变化过大、航向偏差超过 6 度、明显倾斜或目标改变时，会舍弃预规划。每次预规划都计入请求上限，即使计划被舍弃。模型只看到运动中采集的快照，不能持续感知障碍物。

另一种选择是用 `--continuous` 代替 `--rtc`，允许模型一次给出最多三段可见空地上的平移，降低请求频率。两种模式均为可选的对话实验功能。默认模式保留每个动作执行后重新观察、再请求决策的流程。

在会话的 `world-001/public/trace.json` 中，预规划记录包含 `at_ms`（采图时刻）、`landing_ms`（当前段结束时刻）、`wait_s`（模型耗时）和 `blocked_s`（走完当前段后实际等待模型的时间）。前两项是仿真时钟，后两项是实际经过的秒数。
