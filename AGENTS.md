# HUA development guidelines

## A3 simulation

- Keep HUA-5P with SONIC and the named A3 body joint order consistent across the CLI, profiles, physics, telemetry and reports. Both wrists use OmniPicker 3. The public grip command controls the left tool.
- Limit provider inputs to the task, public specifications, RGB images, calibration, proprioception, history and public feedback. Keep object state and contacts in the simulator and independent evaluator.
- Verify outcomes by fresh integration of recorded motor commands. Distinguish the exercise, the kitchen placement task and custom instructions. Preserve the archived R2V2 trace and its recorded prompt.
- Keep offline tests independent of model services. An online Codex experiment requires an explicit positive request limit.

## Validation and packaging

- Run `OPENBLAS_NUM_THREADS=1 HUA_TEST_A3=1 python -m unittest discover -s tests -v` in the A3 environment. Use `tools/check_a3_offline.sh` for a fresh exercise and repeat verification.
- Keep versions in pyproject.toml, CITATION.cff and CITATION.bib in sync.
- Check the source distribution, wheel, local links and CLI examples. Retain provenance for the robot, gripper and policy. Exclude credentials, private files and runs from both packages.
