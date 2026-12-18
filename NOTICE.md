# Humanoid-Use Agent for AgiBot A3

Copyright 2026 Ziyu Qiu (QiuQiuCave)

Original [Humanoid-Use Agent](https://github.com/QiuQiuCave/Humanoid-Use-Agent) software, project documentation, the S1-A-T5 kitchen with its seven generated textures and the retained R2V2 example are accompanied by the [Apache License, Version 2.0](LICENSE). The project evolved from QiuQiuCave/Postman_Deploy revision `542a3272b503363484ca0891ac32dd0f819fab1f`. Earlier Postman documentation credits ccrpRepo/RoboMimic_Deploy for the original deployment framework.

This adaptation changes the simulated body, policy interface, tool linkage, camera geometry, UI, replay checks and tests. External dependencies include MuJoCo, NumPy, SciPy, Pillow, ONNX Runtime and FFmpeg.

## AgiBot A3 and SONIC

The URDF and 63 STL files in [a3_description](a3_description) come from [AgiBotTech/sonic_for_a3 at 0311d71](https://github.com/AgibotTech/sonic_for_a3/tree/0311d712e3d6febbafd58dcb8b09417e4b2a3bb1/gear_sonic/data/assets/robot_description/urdf/a3) and derive from [A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model). See the [Mulan PSL v2 license](a3_description/MulanPSL-2.0.txt) and [upstream third-party notices](https://github.com/AgibotTech/sonic_for_a3/blob/0311d712e3d6febbafd58dcb8b09417e4b2a3bb1/docs/THIRD_PARTY_NOTICES.md).

A3-fast motor parameters and observation conventions follow the AgiBot release, built on NVIDIA GR00T-WholeBodyControl and SONIC. Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. The [upstream notice](a3_description/NOTICE.sonic_for_a3) is preserved verbatim. The installed [089 checkpoint](docs/sonic.md) comes from [sonic-for-a3/sonic](https://huggingface.co/sonic-for-a3/sonic/tree/a4e3b648d49d9eed0b226d8aa5399bbcf1749f2a/089_step136000), with its [license](policy/sonic/089_step136000/LICENSE).

## OmniPicker 3

The project uses a subset of the supplied AgiLink OmniPicker 3 description, version 1.0.0, including the OP3 P0 URDF, STL meshes, vendor documentation and reference linkage script. [The supplied package metadata](omnipicker_3_description/package.xml) identifies the license as BSD without specifying the variant. No standalone text was provided in that source folder. The packaging identifier LicenseRef-OmniPicker-BSD reflects this metadata. Confirm applicable redistribution terms with the supplier before publication.

## University marks

The seal and institutional crests under docs/media belong to [The University of Hong Kong](https://www.hku.hk/en/about-hku/university-identity), [Tsinghua University](https://vi.tsinghua.edu.cn/gk/xxbz/xh.htm) and [Shanghai Jiao Tong University](https://vi.sjtu.edu.cn/index.php/articles/bulletin/13). Each institution sets its own terms for use of its mark.
