<h3 align="center"><a href="https://flatlab-web.github.io/">FlatLab: A Unified Methodology Framework<br>and Simulation-Based Benchmark for Robotic Manipulation of Flat Objects</a></h3>

<p align="center"><strong>ICML 2026</strong></p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/zhu26q.html"><img src="https://img.shields.io/badge/Paper-ICML%202026-green" alt="ICML Paper"></a>
  <a href="https://arxiv.org/abs/2608.14049"><img src="https://img.shields.io/badge/Preprint-arXiv-b31b1b" alt="Preprint"></a>
  <a href="https://flatlab-web.github.io/"><img src="https://img.shields.io/badge/Page-FlatLab-red" alt="Project Page"></a>
  <a href="https://github.com/Han-Wenshuo/FlatLab"><img src="https://img.shields.io/badge/Code-GitHub-blue" alt="GitHub Code"></a>
  <a href="https://huggingface.co/datasets/Hwsss/FlatLab-Asset"><img src="https://img.shields.io/badge/Assets-Hugging%20Face-yellow" alt="Hugging Face Assets"></a>
</p>

[English](README.md)

[![FlatLab overview](docs/img_cover.jpg)](https://proceedings.mlr.press/v306/zhu26q.html)

**FlatLab 总览。** 平台提供超过 100 种平面物体的高保真物理仿真和可配置操作场景，支持自动多模态数据采集、标准化任务和统一评测。

[![FlatLab method framework](docs/img_methodframework.jpg)](https://proceedings.mlr.press/v306/zhu26q.html)

**统一平面物体操作框架。** 策略生成器利用多视角一致性对比学习，从物体点云预测策略。动作执行模块根据该策略和场景点云预测关键位姿，并组合可复用的动作原语。

## 快速开始

FlatLab 平面物体机器人操作的数据采集和训练代码。仓库不包含训练数据或模型权重。

- 策略生成模块根据物体点云预测 A、B 或 C。
- 动作执行模块根据场景点云预测关键位置，每种策略使用独立的 PointNet++ 模型。

### Isaac Sim 下载

FlatLab 的无界面采集使用 Linux 和 [Isaac Sim 4.5.0](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html)。下面以 `~/isaacsim_4.5.0` 为安装目录。若安装在其他位置，修改 `ISAACSIM_ROOT` 即可。

先按[资产说明](assets/README.md)下载仿真和物体资产，再从仓库根目录执行：

```bash
export ISAACSIM_ROOT="$HOME/isaacsim_4.5.0"
"$ISAACSIM_ROOT/python.sh" -m pip install -r requirements.txt
python scripts/check_setup.py --require-simulation-assets
```

采集脚本使用 Isaac Sim 自带的 `python.sh`。仅训练时可以使用 Python 3.10 和 PyTorch。

## 自动数据采集

在仓库根目录运行。每条命令采集一个示例。测试划分需使用独立物体实例。

```bash
bash manipulation_strategy_generator/collect.sh rigid Book 1 --positions 1
bash manipulation_strategy_generator/collect.sh deformable Fabric 1 --positions 1
bash robot_action_execution_module/collect.sh A Disk3 1 train
bash robot_action_execution_module/collect.sh B Keyboard1 1 train
bash robot_action_execution_module/collect.sh C Fabric1 1 train
```

刚体视觉采集使用 `--split Train|Test_Seen|Test_Unseen`。可变形物体采集使用 `--split train|test_seen|test_unseen`。重复运行可能覆盖同名视觉样本。

动作采集依次传入策略、物体、记录编号和数据划分。仅保存完整成功记录。默认最多尝试三次，可通过 `FLATLAB_ATTEMPTS` 修改。

## 演示采集

设置 `FLATLAB_DEMO=1` 后运行动作采集，会在成功记录中保存 `demonstration.npz`，包含图像、深度、场景点云、关节状态、关节目标和末端位姿。

## 模型训练

训练前准备 train、test_seen、test_unseen 三个划分。分类模型默认每批 32 个样本。

```text
data/FlatLab/Data_op_PointCloud_Obj/<split>/Strategy_<A|B|C>/*.ply
data/Strategy<A|B|C>_V2/<split>/<object>/<record>/
    initial_env.ply
    start_pos.txt
    end_pos.txt
```

```bash
python -m pip install -r requirements.txt
python -m manipulation_strategy_generator.train --device cuda:0
python -m robot_action_execution_module.train --data-root data/StrategyA_V2 --device cuda:0
```

模型权重保存到 `outputs/`。分类模型分别按两个测试集选取最佳权重。动作模型只监督位置，默认将预测结果写到数据记录目录。添加 `--skip-prediction-export` 可关闭导出。

## 致谢

感谢 [DexGarmentLab](https://github.com/wayrise/DexGarmentLab) 团队开放源码。FlatLab 的仿真环境组件和采集工具基于其实现。

## 引用

```bibtex
@inproceedings{zhu2026flatlab,
  title = {FlatLab: A Unified Methodology Framework and Simulation-Based
    Benchmark for Robotic Manipulation of Flat Objects},
  author = {Xingyu Zhu and Wenshuo Han and Zhouyu Wang and Yuran Wang and Ruihai
    Wu and Hao Dong and Fan Tang and Hechang Chen and Hyung Jin Chang and Yixing
    Gao},
  booktitle = {Proceedings of the 43rd International Conference on Machine
    Learning},
  series = {Proceedings of Machine Learning Research},
  volume = {306},
  pages = {167064--167086},
  publisher = {PMLR},
  year = {2026},
  url = {https://proceedings.mlr.press/v306/zhu26q.html}
}
```
