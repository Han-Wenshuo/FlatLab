# FlatLab

[arXiv](https://arxiv.org/abs/2608.14049) · [Project Page](https://flatlab-web.github.io/) · [Hugging Face Assets](https://huggingface.co/datasets/Hwsss/FlatLab-Asset)

[简体中文](README.zh-CN.md)

Collection and training code for *FlatLab: A Unified Methodology Framework and Simulation-Based Benchmark for Robotic Manipulation of Flat Objects*.

- **Manipulation Strategy Generator** predicts A, B or C from an object point cloud.
- **Robot Action Execution Module** learns key positions from scene point clouds, with one PointNet++ model per strategy.

Training data and model weights are excluded.

## Get Started

Use Linux and Isaac Sim 4.5.0 for headless collection. Download the [flat-object assets](assets/README.md) first. The robot, scene and table are included. Training on existing data only needs Python 3.10 and PyTorch.

```bash
export ISAACSIM_ROOT=/path/to/isaacsim
"$ISAACSIM_ROOT/python.sh" -m pip install -r requirements.txt
python scripts/check_setup.py --require-simulation-assets
```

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
Data/FlatLab/Data_op_PointCloud_Obj/<split>/Strategy_<A|B|C>/*.ply
Data/Strategy<A|B|C>_V2/<split>/<object>/<record>/
    initial_env.ply
    start_pos.txt
    end_pos.txt
```

```bash
python -m pip install -r requirements.txt
python -m manipulation_strategy_generator.train --device cuda:0
python -m robot_action_execution_module.train --data-root Data/StrategyA_V2 --device cuda:0
```

Checkpoints go to `outputs/`. Classification selects separate checkpoints on the two test splits. Action training exports predictions beside each record unless you pass `--skip-prediction-export`. Only position channels receive supervision.
