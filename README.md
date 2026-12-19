# HUA · AgiBot A3

在 MuJoCo 厨房里，GPT-6.3 Astra 根据三路相机画面控制 A3，从侧面夹起饮料罐，屈肘搬运到食品架上层。

![A3 侧抓、搬运和放置饮料罐，左侧为全身动作，右侧为夹爪近景，三倍速播放](examples/a3-humanlike/preview.webp)

## macOS 安装

以下以 Python 3.12 为例。已安装的用户进入项目目录即可[启动实验](#启动实验)。

```sh
git clone https://github.com/ruanjinchen/HUA-Agibot.git
cd HUA-Agibot
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[a3]'
.venv/bin/python -m hua.a3 check --backend walk-ik
```

- `venv .venv` 创建独立的 Python 环境。后续命令用 `-m` 运行对应模块。
- `pip install -e '.[a3]'` 安装项目和 A3 仿真依赖，修改源码后无需重新安装。
- `check` 离线检查机器人能否站稳、夹爪能否正常开合。

## 启动实验

### 单次任务 · `run`

登录 Codex CLI 后，用首页演示的配置从新场景开始。浏览器里点击「开始」连续执行，或点击「单步」逐轮观察。

```sh
.venv/bin/python -m hua.a3 run \
  --backend walk-ik --motion humanlike \
  --codex --model gpt-6.3-astra --effort high --fast --limit 40 \
  --viewer --viewer-speed 0.5 --viewer-port 0
```

默认任务是把餐桌上的饮料罐放到食品架上层。要换成自己的指令，在命令末尾加上 `--task "走到灶台前面"`。

### 连续对话 · `chat`

在浏览器里输入中文指令。比如先发送「走到餐桌旁」，到达后再发送「抬起左手」。同一会话共用请求额度，重置场景不会补充额度。

```sh
.venv/bin/python -m hua.a3 chat \
  --backend walk-ik --motion humanlike \
  --codex --model gpt-6.3-astra --limit 40 \
  --rtc --rtc-distance 1.2 --viewer-port 0
```

## 参数说明

### 模型与请求额度

**首次试跑可将 `--limit 40` 改为 `--limit 3`。** 每次在线决策会发送任务、三路图像、相机标定、本体状态和近期动作，并消耗 Codex 额度。

| 参数 | 作用 | 默认值或限制 |
| --- | --- | --- |
| `--codex` | 使用已登录的 Codex CLI 调用在线模型 | 需显式指定 `--limit` |
| `--model` | 选择模型，示例使用 `gpt-6.3-astra` | 默认 `gpt-6.2-sol`。模型需支持图像输入和结构化输出 |
| `--effort` | 设置模型的推理强度 | 默认 `high`。可选 `low`、`medium`、`high`、`xhigh`、`max`，取决于模型支持 |
| `--fast` / `--no-fast` | 请求或关闭 Fast 加速 | 默认开启，可能消耗更多额度 |
| `--limit` | 限制本次运行的模型请求总数 | 正整数。被拒绝的动作和弃用的预规划也计数 |
| `--task` | 指定一条任务指令 | 用于 `run`。`chat` 直接在网页输入 |

### 控制器与动作

`--backend` 选择执行动作的控制器，`--motion` 选择动作生成方式。比较三种动作时，只改 `--motion`，保持其余参数一致。

| 参数组合 | 行为 |
| --- | --- |
| `--backend walk-ik` | 首页演示。行走控制器负责步态和平衡，逆运动学计算手臂关节角 |
| `--backend sonic`（默认） | 用 SONIC A3-fast 全身策略跟踪动作 |
| `--motion humanlike` | 首页演示。模型选择抓取方向和持物姿态，空闲手臂能独立摆动 |
| `--motion natural` | 分段抬腕，提示模型从上方接近目标 |
| `--motion baseline`（默认） | 保留原版 HUA 五点指令、轨迹插值和停稳时间 |

### 界面与速度

| 参数 | 作用 |
| --- | --- |
| `--viewer` | 打开实时界面。`run` 省略它会立即执行，`chat` 默认打开界面 |
| `--viewer-speed` | 实时播放倍速，可选 `0.5`、`1`、`2`、`4`。`run` 和 `chat` 默认半速 |
| `--viewer-port` | 本地网页端口，默认 `18765`。设为 `0` 自动选择空闲端口 |
| `--no-browser` | 启动界面服务后只打印网址，方便手动打开 |

### 边走边规划 · 仅 `chat`

| 参数 | 作用 |
| --- | --- |
| `--rtc` | 空手直行时，当前段走到约 20% 就请求下一段动作 |
| `--rtc-distance` | 配合 `--rtc` 限制每段距离，范围 0.32–2.5 米。`humanlike` 和 `natural` 默认 1.2 米，`baseline` 默认 2.5 米 |
| `--continuous` | 一次请求最多规划三段平移。与 `--rtc` 二选一 |

默认每段结束后再请求下一步。`--rtc` 能提前规划，但模型回复较慢时仍会等待。`walk-ik` 每段末尾都会停稳。

<details>
<summary>更多参数 · 场景、模型接口与离线练习</summary>

| 参数 | 作用 |
| --- | --- |
| `--controller hua-5p` | 指定五点控制接口，控制骨盆、双腕和双脚踝。目前仅支持此值 |
| `--scene kitchen` / `--seed 1401` | 厨房场景与初始种子固定，通常可省略。`--seed` 仅用于 `run` |
| `--provider module:factory` | 接入自定义模型，与 `--codex` 二选一。详见[模型接口](docs/protocol.md#模型接口) |
| `--astra` / `--astra-model` | 兼容旧命令，分别等同于 `--codex` 和 `--model` |
| `chat --replay` | 在对话框发送「演示」执行离线练习。不能同时使用在线模型、`--rtc` 或 `--continuous` |
| `-h` / `--help` | 查看当前子命令的全部参数，例如 `.venv/bin/python -m hua.a3 run --help` |

`demo` 用于离线检查行走、抬腕和夹爪开合。`transfer` 用固定厨房的本地视觉策略搬罐，两者都不调用在线模型。

</details>

## 保存与回放

### 保存实验

程序自动在 `runs/` 下创建新目录。`run` 使用终端打印的实验目录。`chat` 结束会话后，选择会话目录中的 `world-001` 等子目录。

- `--output runs/test-01` 指定新的保存目录，请使用尚未创建的目录。
- `--video` 让 `run`、`demo` 或 `transfer` 结束后额外生成 `replay.mp4`。

### 离线回放 · `replay`

macOS 使用 `mjpython` 打开 MuJoCo。下面从第 16 秒开始，半速回看首页的抓取动作，不消耗模型额度。

```sh
.venv/bin/mjpython -m hua.a3 replay examples/a3-humanlike --start 16 --speed 0.5 --once
```

| 参数 | 作用 |
| --- | --- |
| `examples/a3-humanlike` | 记录目录。可替换为自己的实验目录或旧版示例 `examples/a3-walk-ik` |
| `--start` | 起播时间，单位为仿真秒。默认从 0 秒开始，须小于记录总时长 |
| `--speed` | 回放倍速，默认 1，可填任意正数 |
| `--once` | 播放一次后退出，省略时循环播放 |

空格暂停或继续，左右方向键跳转 5 秒，鼠标拖动旋转视角。

<details>
<summary>导出视频与复核记录</summary>

```sh
.venv/bin/python -m hua.a3 video examples/a3-humanlike --view hand --output runs/hand.mp4
```

`--view hand` 导出左夹爪近景，默认 `follow` 为全身跟拍。`video` 的 `--output` 必填，指定一个尚不存在的 MP4 文件。

完整的 `run` 目录还支持 `verify` 复核电机指令和 `report` 生成双视角 HTML。`report` 需要用 `--output` 指定新的 HTML 文件。仓库中的轻量示例仅支持回放和视频导出。

</details>

[实验与模型接口](docs/protocol.md) · [原始 HUA 项目](https://github.com/QiuQiuCave/Humanoid-Use-Agent) · [资源与授权](NOTICE.md)
