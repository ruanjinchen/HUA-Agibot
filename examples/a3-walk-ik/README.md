# A3 从餐桌搬运饮料罐到食品架

[下载双视角视频](https://github.com/ruanjinchen/HUA-Agibot/raw/refs/heads/main/examples/a3-walk-ik/demo.mp4) · [16 次决策](decisions.json) · [实验配置](scene.json) · [运行摘要](summary.json) · [验收报告](verification.json)

本次实验编号为 `20261219-100216-run-f76fbe`。GPT-6.3 Astra 收到的 S1-A-T5 原始指令如下。

> Take the beverage can from the dining table and put it on the upper shelf of the pantry rack.

模型根据头部、左腕和侧面三路 RGB 图像、本体状态和历史反馈规划动作。它先把左侧的灰色推车列为候选，夹起红罐后根据柜门、开放隔板和蓝瓶改选了右侧的木质食品架。第 8、9 次决策记录了这个判断。行走控制器和手臂 IK 负责跟踪五点目标，整轮没有调用固定路线的 `transfer` 策略。

## 对照视频看决策

[视频](demo.mp4)以 1 倍仿真速度播放。左侧是全身跟拍，右侧为左夹爪近景，中文说明概括了各轮动作。两个视角均由记录离线渲染。视频保留了 57.4 秒的全部仿真动作，省去了约 350 秒的在线推理等待。

| 仿真时间 | 决策 | 画面中的动作 |
| --- | --- | --- |
| 0.00–16.60 秒 | 初始化、1–2 | 站稳后分两段走向餐桌 |
| 16.60–22.96 秒 | 3–5 | 抬腕越过桌沿，从罐口正上方下探 |
| 22.96–27.14 秒 | 6–7 | 24.48 秒开始闭合夹爪，随后竖直提罐 |
| 27.14–44.02 秒 | 8–9 | 后退避开餐桌，持罐走向木质食品架 |
| 44.02–52.72 秒 | 10–13 | 抬高罐底，靠近蓝瓶右侧空位，分两段下放 |
| 52.72–57.40 秒 | 14–16 | 54.24 秒开始松开夹爪，撤手，模型报告完成 |

## 独立物理验收

原始记录经 1 kHz 电机指令重新积分，13 项检查通过了 12 项。双侧夹持持续 26.74 秒，期间罐子水平净位移约 2.38 米。撤手后，罐子位于目标区域内，货架独立承重，夹爪与罐子的最小间距约 9.5 厘米。

唯一未通过的检查是 `stable`。下表使用最后 0.5 秒的峰值，取自原始物理记录。模型在第 16 次决策返回 `finish`，评估器仍判定 `placement_complete: false` 和 `passed: false`。

| 指标 | 测得峰值 | 要求 |
| --- | ---: | ---: |
| 罐身倾角 | 0.158° | ≤ 8° |
| 线速度 | 0.0243 m/s | < 0.02 m/s |
| 角速度 | 0.4432 rad/s | < 0.15 rad/s |

## 在 MuJoCo 里回放

按[安装说明](../../README.md#首次安装)准备环境后，从仓库根目录运行。可以用空格暂停、方向键跳转 5 秒、鼠标拖动旋转视角。

```sh
.venv/bin/mjpython -m hua.a3 replay examples/a3-walk-ik
.venv/bin/mjpython -m hua.a3 replay examples/a3-walk-ik --start 22 --speed 0.5
```

也可以单独导出左夹爪视角。请选择尚未使用的输出文件名。

```sh
.venv/bin/python -m hua.a3 video examples/a3-walk-ik --view hand --output runs/a3-hand.mp4
```

`replay.npz` 每 10 毫秒保留原始关节位置和速度，含首尾共 5,741 个采样点。25 fps 视频的每一帧都对应原始采样点。`decisions.json` 保留了动作、模型报告的视觉依据和进度，时间以毫秒计。以上回放和导出均不调用模型。

`summary.json` 中的哈希对应原始 1 kHz 数据流。此处的轻量回放仅供查看。重新执行 `verify` 需要完整的原始实验目录，包括电机指令、观测图像和逐轮输入。要做一次新的在线实验，请参照[行走控制器与手臂 IK](../../README.md#行走控制器与手臂-ik)。
