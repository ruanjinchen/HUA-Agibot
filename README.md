# HUA · AgiBot A3

在 MuJoCo 厨房里，GPT-6.3 Astra 根据三路相机画面控制 A3，从侧面夹起饮料罐，屈肘搬运到食品架上层。

![A3 侧抓、搬运和放置饮料罐，左侧为全身动作，右侧为夹爪近景，三倍速播放](examples/a3-humanlike/preview.webp)

## macOS 安装

```sh
git clone https://github.com/ruanjinchen/HUA-Agibot.git
cd HUA-Agibot
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[a3]'
.venv/bin/python -m hua.a3 check --backend walk-ik
```

## 启动实验

登录 Codex CLI 后运行，在浏览器里点击「开始」。

```sh
.venv/bin/python -m hua.a3 run --backend walk-ik --motion humanlike --codex --model gpt-6.3-astra --limit 40 --viewer --viewer-port 0
```

用 `--limit` 设置在线请求上限，用 `--task "走到灶台前面"` 自定义任务。把 `run` 换成 `chat` 可连续输入指令。

## 离线回放

```sh
.venv/bin/mjpython -m hua.a3 replay examples/a3-humanlike
```

[实验参数与动作模式](docs/protocol.md) · [原始 HUA 项目](https://github.com/QiuQiuCave/Humanoid-Use-Agent) · [资源与授权](NOTICE.md)
