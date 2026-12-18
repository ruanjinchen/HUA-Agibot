# Mac 上运行 AgiBot A3

在终端进入项目目录。当前电脑的项目位置为 `~/Desktop/HUA-Agibot`。

```sh
cd ~/Desktop/HUA-Agibot
unset MUJOCO_GL PYOPENGL_PLATFORM
source .venv/bin/activate
python -m hua.a3 check
```

若在另一份源码中首次安装，请先在根目录执行下面三行。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[a3]'
```

## 独立实验

```sh
python -m hua.a3 run --codex --limit 3 --viewer --viewer-port 0
```

本命令调用已登录的 Codex CLI。每轮会向 GPT-6.2 Sol 发送当前仿真三路相机图片及公开状态。点击「开始」后，最多发起 3 轮在线决策。按「单步」可逐轮检查动作、反馈和拒绝原因。模型思考时仿真时钟暂停。程序会在每次启动时建立新的运行目录和本地浏览器地址。终端关闭后，正在运行的服务可能停止。

需要自行输入任务时，使用 `python -m hua.a3 chat --codex --limit 3 --viewer-port 0`。这是另一次在线会话，任务和重置共享该会话额度。

## 不调用在线模型

- 双击 `tools/HUA-Console.command` 使用[键盘控制台](docs/skydive.md)。双屏可用 `tools/HUA-Dual.command`。
- `python -m hua.a3 demo --viewer --viewer-port 0` 打开离线动作测试。
- `tools/check_a3_offline.sh` 自动检查模型、创建新仿真并独立验证力矩记录。
- 若出现资源校验失败，检查 `HUA_A3_ASSETS` 和[资源清单](docs/a3.md)。正常使用无需设置环境变量。
