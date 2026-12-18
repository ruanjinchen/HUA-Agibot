# SONIC A3-fast

The [AgiBot release](https://github.com/AgibotTech/sonic_for_a3/tree/0311d712e3d6febbafd58dcb8b09417e4b2a3bb1) provides the 089 description, motor parameters, reference simulation and [089 export manifest](https://github.com/AgibotTech/sonic_for_a3/blob/0311d712e3d6febbafd58dcb8b09417e4b2a3bb1/a3_hf_manifest_089.json). The [ONNX checkpoint](https://huggingface.co/sonic-for-a3/sonic/blob/a4e3b648d49d9eed0b226d8aa5399bbcf1749f2a/089_step136000/onnx/model_step_136000_a3_fast.onnx) has 58,138,265 bytes and SHA-256 `7225c52ecc8ca8866f2b0ec58d938806fe6479fc07f7df9e88d2e310bcefa5bc`. The local adapter runs the fused graph on CPU with ONNX Runtime.

## One control cycle

1. [HUA-5P](../hua/a3/five_point.py) checks the reference poses and interpolates the current accepted command at 50 Hz.
2. [Reference IK](../hua/a3/sonic/ik.py) projects the wrists and ankles into 29 joint angles on a private kinematic copy. The next decision is unknown. Lookahead ends at the current target.
3. [The policy](../hua/a3/sonic/policy.py) reorders the named joints into the network order. Its 1,570-value input contains 640 reference values and 930 proprioceptive values. Ten reference frames contain joint angles, velocities and relative base orientation. Ten history frames contain angular velocity, joint offsets, joint velocities, previous actions and gravity. History is grouped by field, oldest first.
4. The 29 outputs are clipped to ±20, reordered and scaled by the A3 exp023 joint parameters. HUA adds [stride and wrist feedback](../hua/a3/sonic/feedback.py). Two separate drives control the OP3 tools.
5. MuJoCo integrates 20 steps of 1 ms each with force limits. The trace saves network inputs, outputs, targets, applied controls and states. Independent evaluation re-integrates the controls from reset.

This is a HUA adaptation using the [serial body model](a3.md). Tracking errors are observable, especially during short walks and turns. Inspect actual poses before issuing the next command. Reproducing exact floating-point samples may require the same CPU, package versions and BLAS thread count.
