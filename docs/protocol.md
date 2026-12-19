# A3 实验与模型接口

按[首页说明](../README.md#macos-安装)安装，在项目根目录执行命令。macOS 若设置了其他渲染后端，可先执行 `unset MUJOCO_GL PYOPENGL_PLATFORM`。

## 独立实验与对话

`run` 从新场景开始，默认任务是把餐桌上的饮料罐放到食品架上层。加 `--task` 更换任务。`chat` 允许在同一场景连续下指令。

```sh
.venv/bin/python -m hua.a3 chat --backend walk-ik --motion humanlike \
  --codex --model gpt-6.3-astra --limit 40 --rtc --viewer-port 0
```

在线决策会发送任务、三路仿真图像、相机标定、本体状态及近期动作，消耗模型额度。点击「单步」可以逐轮检查。

| 参数 | 用法 |
| --- | --- |
| `--model` | 选择账号可用且支持图像和结构化输出的模型。省略时为 `gpt-6.2-sol` |
| `--limit 40` | 本次最多 40 次请求。动作被拒、预规划被舍弃和重置前的请求都计入上限 |
| `--effort` | 推理强度默认为 `high`，可按模型能力调整 |
| `--fast` / `--no-fast` | 默认请求 Fast，可能消耗更多额度 |
| `--viewer-speed 0.5` | 在线实验默认半速，网页可调。仿真步长保持 1 毫秒 |
| `--viewer-port 0` | 自动选择空闲的本地端口 |

## 控制器与动作模式

首页演示用 `--backend walk-ik`。行走控制器每秒计算 250 次力矩，手臂每秒求解 50 次逆运动学。左夹爪闭合时手腕短暂回收，补偿指垫前移。默认后端为 [SONIC A3-fast](sonic.md)。两个后端共用 [A3 和 OmniPicker 3](a3.md)，提示词、侧视分辨率与指垫接触参数有差异。

| `--motion` | 行为 |
| --- | --- |
| `baseline` | 默认模式，保留原版 HUA-5P 提示词、插值和停稳时间 |
| `natural` | 分段抬腕，提示模型从上方接近目标，空手行走时双臂摆动 |
| `humanlike` | 模型选择抓取方向和持物姿态，控制器按夹持中心规划曲线，空闲手臂独立摆动 |

`humanlike` 向模型提供肩肘位置。逆运动学优先跟踪目标，在有余量时降低肘部、减少外展和折腕。若模型指定边走边收臂，收臂会较早完成，外伸则靠后。站定动作后的停稳时间为 0.52 秒。`natural` 和 `humanlike` 在轨迹上采样检查可达性，仍可能发生碰撞。仿真中的接触参数未经实机标定。

## 边走边规划

`chat --rtc` 适用于空手、朝向不变且双腕随身体平移的步行。执行到约 20% 时采集图像，请求下一段动作。`--rtc-distance` 控制每段平移距离上限，范围为 0.32 至 2.5 米。`natural` 和 `humanlike` 默认 1.2 米，`baseline` 默认 2.5 米。

落点偏差在 4 厘米以内时由步态控制器调整。超过 4 厘米且不超过 55 厘米时，按实测落点修正下一段位移。偏差过大或航向误差超过 6 度时，系统舍弃预规划并重新观察。

SONIC 的 `natural` 和 `humanlike` 可以在新决策及时返回且方向和落点满足要求时连续迈步。`walk-ik` 在每段末尾停稳。也可把 `--rtc` 换成 `--continuous`，让模型一次规划最多三段平移。

## 模型接口

`run --provider module:factory --limit 3` 接受返回模型适配器的 Python 工厂。适配器应实现 `respond(request) -> str`。接入兼容 Chat Completions 的服务可设置 `HUA_CHAT_MODEL`、`HUA_CHAT_URL` 和可选的 `HUA_CHAT_KEY`，并使用 `--provider hua.chat:Chat`。

请求包含 `system`、JSON 格式的 `payload`、三张 PNG 图像 `rgb` 和 `response_schema`。头部和左腕图像为 640×480。侧视图在 `walk-ik` 下为 1152×864，在 SONIC 下为 640×480。模型看不到物体真值或接触力。

响应包含 `action`、`evidence`、`progress`。用 `.venv/bin/python -m hua schema a3` 查看格式。`five_point` 指定骨盆、双腕、双脚踝的位姿及 `state_version`、`duration_s`、`support`、`grip`。参考坐标系原点在目标骨盆正下方的地面，X 朝前、Y 朝左、Z 朝上，单位为米和度。步行时五个坐标都要包含本段位移。拒绝动作后观测和版本保持不变。

## 离线运行与复核

`demo` 测试行走、抬腕和空夹爪开合。`transfer` 使用针对固定厨房标定的本地视觉路线和 SONIC，仅作离线对照。两者均不调用模型。

```sh
.venv/bin/python -m hua.a3 demo --backend walk-ik --motion humanlike --viewer --viewer-port 0
.venv/bin/python -m hua.a3 transfer --viewer --viewer-port 0
```

`replay` 可以打开仓库的 `examples/a3-humanlike` 或 `examples/a3-walk-ik`。空格暂停，方向键跳转 5 秒，拖动鼠标旋转视角。两份轻量回放均按 100 Hz 采样。完整的独立实验保存在 `runs/` 下，复核时用终端打印的目录替换下方路径。

```sh
world="runs/实验目录"
.venv/bin/python -m hua.a3 verify "$world"
.venv/bin/mjpython -m hua.a3 replay "$world" --speed 0.5
.venv/bin/python -m hua.a3 video "$world" --view hand --output "$world/hand.mp4"
.venv/bin/python -m hua.a3 report "$world" --output "$world/report.html"
```

`verify` 校验逐轮输入、模型输出与轨迹，并从初始状态重新施加电机指令。只有原始任务使用搬罐判据。对话记录按 `world-001` 等子目录保存。手动操作可参阅[键盘控制台](skydive.md)。旧版 R2V2 记录用 `.venv/bin/python -m hua replay examples/S6-D-T6/r2v2.json` 查看。
