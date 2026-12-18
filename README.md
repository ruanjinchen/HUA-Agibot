# 智元 AgiBot A3 的 HUA 仿真实验

在浏览器里输入「走到灶台前面」，观察 A3 如何根据头部、左腕和侧面三路画面规划路线。到达后可以继续发指令，也可以在 MuJoCo 里回看整段动作。

本项目基于 [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent)，用 [智元 SONIC A3-fast](https://github.com/AgibotTech/sonic_for_a3) 控制 A3 的全身运动。两腕均装有 OmniPicker 3。模型可以移动双腕、控制左夹爪开合，右夹爪保持张开。

[首次安装](#首次安装) · [中文对话](#中文对话) · [边走边规划](#边走边规划) · [独立实验](#独立实验) · [本地回放](#本地回放)

## 首次安装

以下命令假设你使用 macOS 和 Python 3.12。已有项目和虚拟环境时，直接进入项目根目录，从[中文对话](#中文对话)开始。

```sh
git clone https://github.com/ruanjinchen/HUA-Agibot.git
cd HUA-Agibot
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[a3]'
.venv/bin/python -m hua.a3 check
```

仓库内含 A3 和夹爪的模型、网格及 ONNX 策略。检查命令会加载厨房场景，让 A3 站稳并测试左夹爪。想先离线试跑，可以执行下面的命令，观察行走、抬腕和夹爪开合。

```sh
.venv/bin/python -m hua.a3 demo --viewer --viewer-port 0
```

## 中文对话

使用已登录的 Codex CLI 启动对话。默认模型是 GPT-6.2 Sol。浏览器打开后，在右侧输入任务，点击「发送」。

```sh
.venv/bin/python -m hua.a3 chat --codex --model gpt-6.2-sol --effort low --rtc --limit 40 --viewer-port 0
```

可以依次试试下面几条指令，观察每一步的实际效果。

1. 「走到灶台前面，避开餐桌和推车。」
2. 「停在原地，抬起左手，张开夹爪。」
3. 「把左手放下，向右转 30 度。」

勾选「只执行一轮」可以逐次查看模型判断。连续运行时，可以点击「更新目标」改变下一步任务。「重置场景」会让机器人和物品回到初始状态，已消耗的请求次数仍然计入本次会话。

**在线请求会消耗账户额度。** 每次请求会发送任务、三路仿真图像、相机标定、本体状态和近期动作记录。回放和离线演示不调用在线模型。

| 参数 | 用法 |
| --- | --- |
| `--model` | 填写当前账户可用且支持图像输入与结构化输出的模型 ID，例如 `gpt-6.3-astra`。可直接更换，无需改代码。 |
| `--limit 40` | 本次会话最多发出 40 次模型请求。一条指令可能需要多次请求，被拒绝的动作和舍弃的预规划也计入上限。 |
| `--effort low` | 降低推理强度。默认值为 `high`，可按模型支持情况调整。 |
| `--fast` | 请求加速服务，可能消耗更多额度。 |
| `--viewer-port 0` | 自动选择空闲的本地端口。 |

## 边走边规划

开启 `--rtc` 后，A3 在符合条件的平移轨迹执行到约 20% 时采集新画面，请求模型规划下一段，同时继续行走。走完当前段时，如果模型尚未回复，A3 会停下等待。转向、抓取和确认任务完成仍需停稳后观察。

- 水平偏差在 4 厘米以内时，由步态控制器调整。
- 偏差超过 4 厘米且不超过 55 厘米时，系统从实测位置重新计算到下一目标的位移。单段最长 2.5 米。
- 偏差过大、修正方向变化过大、航向误差超过 6 度或身体明显倾斜时，系统会舍弃预规划并重新观察。

也可以将 `--rtc` 换成 `--continuous`，让模型一次规划最多三段平移。两种模式只能选一种。去掉这两个参数后，系统每完成一个动作就重新观察，再请求模型决策。

## 独立实验

`run` 每次从新场景开始。默认任务是把餐桌上的饮料罐放到置物架上层。下面的命令最多发出 3 次请求，适合检查模型能否根据动作结果继续决策。尝试完整任务时可以提高上限。

```sh
.venv/bin/python -m hua.a3 run --codex --limit 3 --viewer --viewer-port 0
```

点击「开始」连续运行，或点击「单步」逐轮检查。可用 `--task "走到灶台前面"` 指定其他任务。只有原始搬罐任务使用上架成功判据。

运行结束后，查看终端打印的实验目录。`summary.json` 记录请求次数和停止原因，`verification.json` 记录从初始状态重新施加力矩后的物理验收结果。模型声明完成后，仍需检查 `placement_complete` 是否为真。

## 本地回放

在对话界面点击「结束会话」，等终端完成保存。每次重置都会新建一个场景目录。先列出已有的物理记录。

```sh
find runs -name physics.npz | sort
```

将下面的 `world` 改成要回看的 `physics.npz` 所在目录。对话记录通常在 `runs/会话目录/world-001`，独立实验记录直接放在实验目录内。

```sh
world="runs/会话目录/world-001"
.venv/bin/mjpython -m hua.a3 replay "$world"
```

在 MuJoCo 窗口中，按空格暂停或继续，左右方向键跳转 5 秒，鼠标拖动旋转视角，滚轮缩放。加上 `--start 55 --speed 0.5` 可从第 55 秒开始半速回看。

需要导出视频时，选择尚未使用的文件名。以下命令会分别生成全身跟拍和左夹爪近景。

```sh
.venv/bin/python -m hua.a3 video "$world" --output "$world/replay.mp4"
.venv/bin/python -m hua.a3 video "$world" --view hand --output "$world/hand.mp4"
open "$world/replay.mp4"
```

对话目录的 `public/trace.json` 保存各轮时间和执行结果。查看 RTC 预规划时，可以比较 `wait_s`（模型推理耗时）与 `blocked_s`（走完当前段后等待模型的时间）。

## 开发与验证

```sh
bash tools/check_a3_offline.sh
OPENBLAS_NUM_THREADS=1 HUA_TEST_A3=1 .venv/bin/python -m unittest discover -s tests -v
```

本项目仅用于仿真研究。腰部和踝部采用串联关节近似，夹爪安装位置、接触和驱动参数为仿真估计值。场景中的部分家具是固定几何体，无法通过操作把手打开。

[Mac 使用说明](MAC_HANDOFF.md) · [机器人与夹爪](docs/a3.md) · [SONIC 策略](docs/sonic.md) · [模型接口](docs/protocol.md) · [资源来源与授权](NOTICE.md)
