<h3 align="center"><a href="https://flatlab-web.github.io/">FlatLab: A Unified Methodology Framework<br>and Simulation-Based Benchmark for Robotic Manipulation of Flat Objects</a></h3>

<p align="center"><strong>ICML 2026</strong></p>

<p align="center">
  <a href="https://proceedings.mlr.press/v306/zhu26q.html"><img src="https://img.shields.io/badge/Paper-ICML%202026-green" alt="ICML Paper"></a>
  <a href="https://arxiv.org/abs/2608.14049"><img src="https://img.shields.io/badge/Preprint-arXiv-b31b1b" alt="Preprint"></a>
  <a href="https://flatlab-web.github.io/"><img src="https://img.shields.io/badge/Page-FlatLab-red" alt="Project Page"></a>
  <a href="https://github.com/Han-Wenshuo/FlatLab"><img src="https://img.shields.io/badge/Code-GitHub-blue" alt="GitHub Code"></a>
  <a href="https://huggingface.co/datasets/Hwsss/FlatLab-Asset"><img src="https://img.shields.io/badge/Assets-Hugging%20Face-yellow" alt="Hugging Face Assets"></a>
</p>

[简体中文](README.zh-CN.md)

[![FlatLab overview](docs/img_cover.jpg)](https://proceedings.mlr.press/v306/zhu26q.html)

**FlatLab overview.** The platform provides high-fidelity simulation for over 100 flat objects, configurable scenarios, automated multimodal data collection, standardized tasks, and unified evaluation.

[![FlatLab method framework](docs/img_methodframework.jpg)](https://proceedings.mlr.press/v306/zhu26q.html)

**Unified manipulation framework.** The strategy generator uses multi-view contrastive learning to predict a strategy from the object cloud. The action execution module uses that strategy and the scene cloud to predict key poses and sequence reusable motion primitives.

## Get Started

This repository provides data collection and training code for both modules.

- **Manipulation Strategy Generator** predicts A, B or C from an object point cloud.
- **Robot Action Execution Module** learns key positions from scene point clouds, with one PointNet++ model per strategy.

Training data and model weights are excluded.

### Isaac Sim Download

Headless collection uses Linux and [Isaac Sim 4.5.0](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html). The commands below assume Isaac Sim is installed at `~/isaacsim_4.5.0`. Set `ISAACSIM_ROOT` to your installation path if it differs.

Follow the [asset setup](assets/README.md), then run these commands from the repository root:

```bash
export ISAACSIM_ROOT="$HOME/isaacsim_4.5.0"
"$ISAACSIM_ROOT/python.sh" -m pip install -r requirements.txt
python scripts/check_setup.py --require-simulation-assets
```

Collection scripts use the bundled `python.sh`. For training on existing data, use Python 3.10 and PyTorch.

## Automated Data Collection

Run from the repository root. Each command below collects one example. Use a different object split for each test set.

```bash
bash manipulation_strategy_generator/collect.sh rigid Book 1 --positions 1
bash manipulation_strategy_generator/collect.sh deformable Fabric 1 --positions 1
bash robot_action_execution_module/collect.sh A Disk3 1 train
bash robot_action_execution_module/collect.sh B Keyboard1 1 train
bash robot_action_execution_module/collect.sh C Fabric1 1 train
```

Vision splits use `--split Train|Test_Seen|Test_Unseen` for rigid objects and `--split train|test_seen|test_unseen` for deformable objects. Repeated vision commands can overwrite samples.

Action arguments are strategy, object, record number and split. Only successful trials with complete files are saved. Set `FLATLAB_ATTEMPTS` to change the default of three attempts.

## Demonstration collection

Set `FLATLAB_DEMO=1` before running the action collector to save `demonstration.npz` with each successful trial.

## Model Training

Populate all three splits before training. The default classifier batch size requires at least 32 training samples. Replace A with B or C to train the other action models.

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

Checkpoints go to `outputs/`. Classification selects separate checkpoints on the two test splits. Action training exports predictions beside each record unless you pass `--skip-prediction-export`. Only position channels receive supervision.

## Acknowledgments

We thank the [DexGarmentLab](https://github.com/wayrise/DexGarmentLab) team for releasing the simulation components and collection utilities that FlatLab builds on.

## Citation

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
