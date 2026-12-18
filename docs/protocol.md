# Running a new HUA experiment

Start each episode with a fresh output directory. From the project root in the activated A3 environment, run the following for up to three online GPT-6.2 Sol decisions.

```sh
python -m hua.a3 run --codex --limit 3 --viewer --viewer-port 0
```

The browser starts paused. **Start** runs continuously and **Step** runs a decision. Omitting the viewer starts immediately. For multiple interactive instructions in one session, use `python -m hua.a3 chat --codex --limit 3 --viewer-port 0`. All tasks and resets in that session share its budget. Each new invocation has its own budget. Both modes use your signed-in Codex account and send the task, three simulation views, public states and recent decision history. No model is needed for `demo`, `check` or `skydive`.

## Provider interface

`run --provider module:factory --limit 3` accepts a Python factory returning an object with `respond(request) -> str`. For a Chat Completions endpoint that accepts image inputs and structured responses, set `HUA_CHAT_MODEL`, `HUA_CHAT_URL` and optionally `HUA_CHAT_KEY`, then use `--provider hua.chat:Chat`. Choose an endpoint that you authorize to receive the simulated data. `--task` overrides the default beverage-can instruction. Only the original kitchen instruction receives a placement verdict.

A request contains `system`, the JSON `payload`, three PNGs in `rgb` and a `response_schema`. The head, left wrist and side views are 640 × 480. The public observation includes calibrated cameras, measured and reference link poses, tool offsets, jaw width, grip and a state version. The provider gets no simulator object poses or contact forces.

Return a JSON string with `action`, `evidence` and `progress`. Run `python -m hua schema a3` for the complete schema. A `five_point` action contains all five link poses, `state_version`, `duration_s`, `support` and `grip`. Pose units are metres and degrees in the reference pelvis ground frame. X points forward, Y left and Z up. Keep both ankles fixed for two-foot support. For walking, translate all five poses by the same displacement, at most 2.5 m per command. A rejection consumes a request and returns the same images and version. Accepted motion advances the version. Terminal actions are `finish` and `abort`.

## Evidence and evaluation

The CLI prints the run directory. Set `run` to that path and choose unused output filenames.

```sh
python -m hua.a3 verify "$run"
python -m hua.a3 video "$run" --output "$run/replay.mp4"
python -m hua.a3 video "$run" --view hand --output "$run/hand.mp4"
python -m hua.a3 report "$run" --output "$run/report.html"
```

The HTML embeds videos, observations, model replies and the verified score. The public trace stores the image digests and each action receipt. The simulator separately saves physics and replay checks. `request_limit` means the budget ran out. `finish` requests a final hold for physical evaluation. Check `placement_complete` and `passed` in `verification.json`. A correct replay can reproduce a failed placement. Data from the offline exercise has separate `exercise_checks`.

Use `python -m hua replay examples/S6-D-T6/r2v2.json` for the independent R2V2 archive.


## Model selection and walking

Use `--codex --model MODEL_ID` with either `chat` or `run`. The default is `gpt-6.2-sol`. The CLI accepts model IDs without a fixed catalog. Choose a model with image and structured response support on your account. The older flags `--astra` and `--astra-model` remain aliases.

With `chat --rtc`, a walking request starts on the first 50 Hz tick at or after 20% of the moving trajectory. The trace records `trigger_tick`, `walk_ticks`, `planned_xy`, `landing_pose`, `reference_shift_xy` and `corrected_xy`. XY units are metres in the planned landing frame. For errors above 4 cm and up to 55 cm, the controller translates the five reference poses by the measured offset and subtracts that offset from the next displacement. It bounds travel at 2.5 m and rejects sharp changes or excessive tilt and heading error. Simulated joint positions remain untouched.
