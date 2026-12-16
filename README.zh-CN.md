# FlatLab

[arXiv 论文](https://arxiv.org/abs/2608.14049) · [项目主页](https://flatlab-web.github.io/) · [Hugging Face 资产](https://huggingface.co/datasets/Hwsss/FlatLab-Asset)

[English](README.md)

FlatLab 平面物体机器人操作的数据采集和训练代码。仓库不包含训练数据或模型权重。

- 策略生成模块根据物体点云预测 A、B 或 C。
- 动作执行模块根据场景点云预测关键位置，每种策略使用独立的 PointNet++ 模型。

## 快速开始

无界面采集使用 Linux 和 Isaac Sim 4.5.0。请先下载[平面物体资产](assets/README.md)。机器人、场景和桌面随包提供。使用已有数据训练可单独使用 Python 3.10 和 PyTorch。

```bash
export ISAACSIM_ROOT=/path/to/isaacsim
"$ISAACSIM_ROOT/python.sh" -m pip install -r requirements.txt
python scripts/check_setup.py --require-simulation-assets
```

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

模型权重保存到 `outputs/`。分类模型分别按两个测试集选取最佳权重。动作模型只监督位置，默认将预测结果写到数据记录目录。添加 `--skip-prediction-export` 可关闭导出。
