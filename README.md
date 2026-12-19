# 智元 AgiBot A3 的 HUA 仿真实验

在浏览器里输入「走到灶台前面」，观察 A3 如何根据头部、左腕和侧面三路画面规划路线。到达后可以继续发指令，也可以在 MuJoCo 里回看整段动作。

本项目基于 [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent)，默认用 [智元 SONIC A3-fast](https://github.com/AgibotTech/sonic_for_a3) 控制 A3 的全身运动。也可选行走控制器与手臂 IK。两腕均装有 OmniPicker 3。模型可以移动双腕、控制左夹爪开合，右夹爪保持张开。

[自主搬罐演示](#a3-自主搬罐演示) · [首次安装](#首次安装) · [行走控制器与手臂 IK](#行走控制器与手臂-ik) · [原始搬罐任务](#原始搬罐任务) · [中文对话](#中文对话) · [边走边规划](#边走边规划) · [独立实验](#独立实验) · [本地回放](#本地回放)

## A3 自主搬罐演示

**把餐桌上的饮料罐放到食品架上层。** 这轮实验使用 GPT-6.3 Astra、行走控制器和手臂 IK。模型根据三路 RGB 图像和本体状态逐步决定怎么走、在哪里抓、放到哪一层。全程用了 16 次请求，上限为 40 次。

[![四倍速预览，A3 走近餐桌，夹起红罐，搬到食品架上层并撤手。右侧同步显示左夹爪近景和模型决策。](examples/a3-walk-ik/preview.webp)](https://github.com/ruanjinchen/HUA-Agibot/raw/refs/heads/main/examples/a3-walk-ik/demo.mp4)

[下载原速视频（1080p，57.4 秒）](https://github.com/ruanjinchen/HUA-Agibot/raw/refs/heads/main/examples/a3-walk-ik/demo.mp4) · [逐步决策与回放说明](examples/a3-walk-ik/README.md) · [物理验收报告](examples/a3-walk-ik/verification.json)

**严格验收通过 12 / 13 项。** A3 把红罐放在蓝瓶旁并撤回左手。罐子保持直立，最后 0.5 秒内的峰值线速度和角速度仍超限，因此本轮未通过稳定性检查，保留原判定 `passed: false`。

安装后可在项目根目录直接回看这轮动作，旋转视角或暂停检查夹爪，不消耗模型额度。

```sh
.venv/bin/mjpython -m hua.a3 replay examples/a3-walk-ik
```

想让 GPT 从头再做一次，请用[行走控制器与手臂 IK](#行走控制器与手臂-ik)一节的 `run --codex` 命令。每次新实验的决策和结果都可能不同。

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

## 行走控制器与手臂 IK

`--backend walk-ik` 在 MuJoCo 中独立计算步态、平衡和手臂动作，不调用 SONIC 神经网络。GPT 仍通过 HUA-5P 指定骨盆、手腕和脚踝目标。用同一语言接口切换控制器，便于比较执行偏差。此实现仅用于 A3 仿真。

先离线检查站立和夹爪，再试走路、抬腕与开合。这两条命令都不请求在线模型。

```sh
.venv/bin/python -m hua.a3 check --backend walk-ik
.venv/bin/python -m hua.a3 demo --backend walk-ik --motion natural --viewer --viewer-port 0
```

用 GPT 独立规划原始厨房任务时，执行下面的命令。点击「开始」后最多发送 40 次请求，按需修改 `--limit`。可用 `--model` 换模型，用 `--task "自己的指令"` 换任务。也可以把 `run` 换成 `chat` 连续对话。

```sh
.venv/bin/python -m hua.a3 run --backend walk-ik --motion natural --codex --model gpt-6.3-astra --effort high --fast --limit 40 --viewer --viewer-speed 0.5 --viewer-port 0
```

- 未指定 `--backend` 时仍用 SONIC。两种后端的指垫、侧视图和提示词有所不同，两轮独立决策也可能不同。比较结果时应记录这些条件。
- 新的 `walk-ik` 运行用 `op3-firm-v2` 指垫。MuJoCo 接触阻抗 `solimp` 的前两项由 0.90、0.95 调为 0.99、0.999，以减小夹持过程中物体缓慢转动的现象。摩擦系数、驱动力上限和指垫尺寸保持原值。这组参数来自仿真对照，未经实机标定。旧记录会按原来的接触设置复核。
- 三路图像仍为同步 RGB。头部和左腕保留 640×480，`walk-ik` 侧视图为 1152×864。每路图像提供对应的 `size_px` 和相机内参。GPT 根据外观、支撑结构、用途和周边地标比较候选物体，最近五轮历史保留模型自己给出的视觉依据。模型看不到物体真值、接触力或验收结果。
- 步态控制器根据预定支撑脚和落脚点规划质心轨迹，每秒 250 次计算电机力矩。手臂每秒 50 次求解 IK，走路时跟随身体，站定时按照实测骨盆位置追踪腕部目标。闭合时手腕会短暂回收，补偿夹指前移。
- 行走会保留起步、交替支撑和刹停时间。对话可用 `--rtc` 提前规划，但每段都要停稳，暂不支持 SONIC 拟人模式的连续拼接。仅验证过平地，急转、碰撞及大幅伸手可能失稳。
- `scene.json` 和 `summary.json` 中的 `controller` 标明后端。`scene.json` 还记录 `pad_model` 和 `prompt_version`。用 `verify` 可从初始状态重新积分电机力矩。新后端的 `physics.npz` 额外记录步态参考 `gait`、计划的左脚负载比例 `left_load` 和腰臂关节目标 `upper_targets`。
- `transfer` 的固定视觉路线按 SONIC 标定，使用其他后端可能在预抓取检查处停止。评估 GPT 自主表现请使用上面的 `run`。

## 原始搬罐任务

HUA 的 S1-A-T5 原题是「把餐桌上的饮料罐放到食品架上层」。上面的[自主搬罐演示](#a3-自主搬罐演示)使用在线模型。下面的 `transfer` 命令用于离线对照，运行后在浏览器里点击「开始」。

```sh
.venv/bin/python -m hua.a3 transfer --viewer --viewer-port 0
```

每次都会新建 MuJoCo 场景，运行本地视觉策略、Natural 五点轨迹和 SONIC 控制器。全程不请求在线模型。与 `demo` 的行走、抬腕练习不同，这里必须实际夹起饮料罐、搬运、放稳并撤手。需要让 Codex 自己规划时，请使用[独立实验](#独立实验)中的 `run --codex`。

这是一条针对固定厨房和初始站位标定的路线。策略用不同站位的头部 RGB 和相机标定三角定位红罐，再以食品架上层的蓝瓶为参照选择放置位置。抓取前检查夹持中心与红罐是否对齐，搬运中检查夹爪开度，撤手后检查目标区域。定位或夹持检查失败时会停止。更换布局、颜色、机器人或物理引擎版本后需要重新验证。

也可以无界面运行并复核。以下命令使用新目录，已有实验不会被覆盖。

```sh
world="runs/transfer-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m hua.a3 transfer --output "$world"
.venv/bin/python -m hua.a3 verify "$world"
.venv/bin/mjpython -m hua.a3 replay "$world"
```

`summary.json` 中的 `strict: true` 和 `verification.json` 中的 `passed: true` 表示完整通过。复核程序用保存的观测和图像重算本地决策，再从初始状态重新施加电机力矩，检查连续双侧夹持、实际搬运、松手、稳定支撑和手部净空。策略本身看不到物体真值或接触力。

## 中文对话

使用已登录的 Codex CLI 启动对话。默认模型是 GPT-6.2 Sol。浏览器打开后，在右侧输入任务，点击「发送」。

```sh
.venv/bin/python -m hua.a3 chat --codex --model gpt-6.2-sol --effort low --motion natural --rtc --limit 40 --viewer-port 0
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
| `--fast` / `--no-fast` | HUA 的 `chat` 和 `run` 使用 Codex 时默认请求 Fast，可能消耗更多额度。用 `--no-fast` 取消加速请求。实际服务由模型和账户决定。 |
| `--viewer-speed 0.5` | 对话和带界面的独立实验默认半速，可在网页切换。无界面运行和物理时间步长不受影响。 |
| `--rtc-distance 1.2` | `chat --rtc` 每次规划的平移距离上限，范围 0.32 至 2.5 米。拟人模式默认 1.2 米，原版默认 2.5 米。 |
| `--viewer-port 0` | 自动选择空闲的本地端口。 |

## 原版与拟人模式对照

`demo`、`run` 和 `chat` 都支持 `--motion`。不填时运行 `baseline`，保留原版 HUA-5P 的提示词、插值、落点修正和停稳时间。两种模式共用 A3、夹爪和厨房，均可通过 `--backend` 选择控制器。

启动拟人模式后，在浏览器输入自己的中文任务。下例最多消耗 3 次请求。做在线对照时，重启程序，只把 `natural` 改成 `baseline`，保持模型、指令、预算和播放速度相同。在线模型每次的决策可能不同。

```sh
.venv/bin/python -m hua.a3 chat --codex --model gpt-6.2-sol --effort low --motion natural --rtc --limit 3 --viewer-port 0
```

想比较同一组动作，先跑下面的离线测试。每次会创建新目录并打印路径，结束后自动从初始状态重新积分电机指令。加上 `--viewer --viewer-port 0` 可以看动作。

```sh
.venv/bin/python -m hua.a3 demo --motion baseline
.venv/bin/python -m hua.a3 demo --motion natural
```

拟人模式使用 A3 几何和实时本体状态。模型能看到中立姿态的外形尺寸、肩宽、臂长、腿长、脚部尺寸、关节限制、实时肩位和质心。系统用当前关节角初始化逆运动学，在轨迹上采样 9 次，检查腕部位置、方向和腿部可达性。超限时会提示先靠近、降低骨盆或调整手腕。这个检查无法保证避开环境障碍物。

起步、收步和抬脚使用五次曲线平滑过渡，行走时配合左右重心转移和屈膝。空手、双腕自然下垂并随身体平移时，手臂与同侧腿反向摆动。站定伸手时，如果预计夹持中心同时抬高至少 8 厘米、向前移动至少 6.5 厘米，系统先抬腕，再向前伸并旋转夹爪，最后落到目标。模型也会收到先确认桌沿间隙的提示。这种路径不能保证全程无碰撞。实际动作取决于所选控制器，参考轨迹的平滑程度与物理仿真的抖动可能不同。

在本机一次相同离线动作测试中，原版和拟人模式分别用时 18.24 秒和 14.40 秒，主要差别来自停稳时间。目标前进 60 厘米，实际分别前进 56.9 和 57.2 厘米。取行走的 2.30 秒，左腕相对骨盆的前后峰峰值分别为 3.4 和 7.4 厘米。用 50 Hz 的骨盆位置三阶差分估计加加速度，参考值的均方根从 27.6 降到 16.4 m/s³，实测值从 91.1 降到 89.2 m/s³。单次测试仅描述这段动作。

## 边走边规划

半速下，1 秒仿真动作约用 2 秒现实时间。想多看几次画面再决定下一步，可设 `--rtc-distance 0.8`。只对空手、双腕随身体平移且朝向不变的连续步行生效。长路线会分段重新请求，不会自动走完剩余距离。落点误差另行补偿。缩短距离会增加每米的请求次数，也会缩短每段能留给模型的思考时间。若常等回复，可以增至 `--rtc-distance 1.8`。相同条件对照实验可显式指定相同的距离、倍速和 Fast 设置。

开启 `--rtc` 后，A3 在符合条件的平移轨迹执行到约 20% 时采集新画面，请求模型规划下一段，同时继续行走。走完当前段时，如果模型尚未回复，A3 会停下等待。转向、抓取和确认任务完成仍需停稳后观察。

- 水平偏差在 4 厘米以内时，由步态控制器调整。
- 偏差超过 4 厘米且不超过 55 厘米时，系统从实测位置重新计算到下一目标的位移。单段最长 2.5 米。
- 偏差过大、修正方向变化过大、航向误差超过 6 度或身体明显倾斜时，系统会舍弃预规划并重新观察。

使用 SONIC 时，`--motion natural --rtc` 还会在收步前检查下一段回复。连续平移均至少 32 厘米、方向差约 26 度以内、跟踪误差小且模型及时返回时，系统会匹配两段的骨盆和双腕速度，交替迈脚，省去中间的停稳等待。修正量逐渐并入下一段，支撑脚只在抬脚后修正。模型迟到、转向、抓取或落点检查失败时仍会停步。交互记录 `world-*/public/trace.json` 的 `joined` 表示是否与下一段拼接，`blocked_s` 记录落地后等待回复的时间。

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

将下面的 `world` 改成要回看的 `physics.npz` 所在目录，或填写仓库自带的 `examples/a3-walk-ik`。对话记录通常在 `runs/会话目录/world-001`，独立实验记录直接放在实验目录内。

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
