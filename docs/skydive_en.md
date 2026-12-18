# AgiBot A3 operator console

Run `python -m hua.a3 skydive` for direct human control. Use `--spectator 2` for a read-only second display. This mode needs no vision service. For autonomous decisions see [the experiment guide](protocol.md).

Press Return to send a command and wait for a fresh measurement. Translations use centimetres and rotations use degrees. Axes follow the reference pelvis heading, with X forward, Y left and Z up. Wrist moves start at the measured tool centre.

| Input | Goal |
| --- | --- |
| `F50` | Walk forward 50 cm |
| `A -10 5` | Move back 10 cm and left 5 cm |
| `T-15` | Turn right 15 degrees |
| `S5`, `S0` | Set squat depth to 5 cm, then stand |
| `L 0 0 2` | Lift the left tool centre 2 cm |
| `R 0 0 2 0 5 0` | Lift the right tool 2 cm and add 5 degrees of pitch |
| `LC`, `LO` | Close and open the left jaw. The right jaw stays open |
| `END`, `ABORT reason` | Declare completion or abort with a reason |

Enable sequences to join up to eight commands with `|`. Each uses the latest observation. `PARTIAL` indicates that motion occurred with a tracking discrepancy. `REJECTED` leaves the pose unchanged. Use measured poses to decide how to proceed.

Reset or end the session to save each world's events, observations, physics, assessment and follow video. Allow export to finish. Run `python -m hua.a3.skydive_review "$world" --check` with the saved world directory to validate a completed review.
