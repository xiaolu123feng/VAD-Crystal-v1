# VAD-Crystal-v1

## 1. 模型目的

在晶体扩散模型的正向扩散过程中，噪声强度从 $t=0$ 逐渐增加到 $t=1$。本 VAE 旨在拟合 **$t=0.1$ 时刻的晶体分布**，从而作为扩散模型从 $t=0.1$ 开始去噪的生成起点。通过这种方式，可以节省扩散模型从 $t=1$ 去噪到 $t=0.9$ 的步数，加速整体生成流程。

## 2. 代码结构

`train.py` 是整个项目的主入口，包含数据加载、VAE 模型定义、双阶段训练循环与损失函数。

训练分为两个阶段：

- **第一阶段（Phase 1）**：训练 `encoder` + `model_MLP`。encoder 将晶体图编码为隐变量，MLP 用于初步解码坐标与晶格。
- **第二阶段（Phase 2）**：使用第一阶段训练好的 `model_MLP` 权重进行初始化，冻结 encoder 与基础 MLP，训练 `model_MLP` + `decoder`（GNN 解码器），对几何结构进行精修。

模型支持两种建模模式：

- **AXL 模式**：同时建模 **元素种类（A）**、**原子坐标（X）** 和 **晶格信息（L）**。
- **XL 模式**：只建模 **原子坐标（X）** 和 **晶格信息（L）**，不预测元素种类（将原子类型置零处理）。

## 3. 文件说明

| 文件 | 功能说明 |
|------|----------|
| `train.py` | 主入口。包含 `CrystalVAE` 模型、`CrystalGraphDataset` 数据集、双阶段训练循环、各类损失函数（位置损失、晶格损失、KL、InfoNCE、密度惩罚、边界惩罚、体积扩张损失等）以及训练曲线绘制。 |
| `encoder.py` | 晶体图编码器。主要实现 `DimeNetPlusPlusWrap`，基于 DimeNet++ 从 OCP 项目改写，用于将晶体图编码为图级别特征；同时包含 `GemNetTEncoder` 封装（当前未在主流程中使用，作为备用编码器）。 |
| `decoder.py` | 第二阶段使用的 `AdvancedGNNDecoder`（3-body GNN 解码器），包含二体边消息、三体角度消息、节点更新与坐标等变更新机制；同时提供 PBC 距离计算、三体索引生成、RBF/AngleExpansion 等辅助函数。 |
| `model_MLP.py` | 提供带残差连接的 MLP 构建器 `ResMLP` 与 `build_mlp`，用于第一阶段的位置/晶格/元素种类解码。 |
| `data_utils.py` | 晶体图构建与 PBC 相关工具函数。包括 CIF 解析、晶格矩阵与参数互转、分数/笛卡尔坐标转换、PBC 距离计算、`radius_graph_pbc`、数据集预处理、StandardScaler 等。 |
| `khot_embeddings.py` | CGCNN 的 k-hot 元素嵌入表，供模型或下游任务使用（主训练流程当前未直接加载）。 |
| `README.md` | 本说明文档。 |

## 4. 环境配置

本项目基于 Python 3，主要依赖如下：

```bash
pip install torch torchvision torchaudio
pip install torch-geometric torch-scatter torch-sparse
pip install pymatgen networkx pandas numpy matplotlib tqdm scikit-learn p-tqdm
```

> 注意：`torch-geometric`、`torch-scatter`、`torch-sparse` 的版本需要与 PyTorch 版本及 CUDA 版本匹配。请根据 [PyTorch Geometric 官方安装指南](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) 选择对应命令。

## 5. 运行方式

1. 准备数据：将数据集处理为 `.pt` 文件（项目使用 MP20），每个样本包含 `lat`（晶格矩阵）、`pos`（分数坐标）、`spec`（原子种类）。
2. 修改 `train.py` 中的 `CONFIG`：
   - `data_path`：指向你的 `.pt` 数据文件路径。
   - `MODEL_MODE`：选择 `"AXL"` 或 `"XL"`。
   - `TRAIN_PHASE`：第一阶段设为 `1`，第二阶段设为 `2`。
   - `PHASE1_WEIGHTS`：第二阶段运行时，指向第一阶段保存的最佳权重文件名（如 `XL_phase1_best.pth` 或 `AXL_phase1_best.pth`）。
3. 运行训练：

```bash
cd qianyan
python train.py
```

### 两阶段训练流程示例

**第一阶段（XL 模式）**：

```python
CONFIG = {
    "MODEL_MODE": "XL",
    "TRAIN_PHASE": 1,
    # ... 其他配置
}
```

运行 `python train.py`，将保存 `XL_phase1_best.pth`。

**第二阶段（XL 模式）**：

```python
CONFIG = {
    "MODEL_MODE": "XL",
    "TRAIN_PHASE": 2,
    "PHASE1_WEIGHTS": "XL_phase1_best.pth",
    # ... 其他配置
}
```

再次运行 `python train.py` 即可开始第二阶段精修。

训练过程中会输出日志到 `vae_training_3d_spread.log`，并在保存最佳模型时同步保存训练曲线图 `training_curves_XL_phase1.png` / `training_curves_XL_phase2.png`。

## 6. 数据集

本项目使用 **MP20** 数据集。数据预处理后的 `.pt` 文件格式如下：

```python
[
    {
        'clean': {
            'lat': Tensor(3, 3),      # 晶格矩阵
            'pos': Tensor(N, 3),      # 分数坐标
            'spec': Tensor(N,),       # 原子种类索引
        }
    },
    ...
]
```

@inproceedings{xie2022cdvae,
  title     = {Crystal Diffusion Variational Autoencoder for Periodic Material Generation},
  author    = {Xie, Tian and Fu, Xiang and Ganea, Octavian-Eugen and Barzilay, Regina and Jaakkola, Tommi},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://openreview.net/forum?id=03RLpj-tc_}
}

@article{jain2013materialsproject,
  title   = {Commentary: The Materials Project: A materials genome approach to accelerating materials innovation},
  author  = {Jain, Anubhav and Ong, Shyue Ping and Hautier, Geoffroy and Chen, Wei and Richards, William Davidson and Dacek, Stephen and Cholia, Shreyas and Gunter, Dan and Skinner, David and Ceder, Gerbrand and Persson, Kristin A.},
  journal = {APL Materials},
  volume  = {1},
  number  = {1},
  pages   = {011002},
  year    = {2013},
  doi     = {10.1063/1.4812323}
}

## 7. 输出文件

| 文件/目录 | 说明 |
|-----------|------|
| `XL_phase1_best.pth` / `AXL_phase1_best.pth` | 第一阶段最佳模型权重。 |
| `XL_phase1_last.pth` / `AXL_phase1_last.pth` | 第一阶段最后一个 epoch 的模型权重。 |
| `XL_phase2_best.pth` / `AXL_phase2_best.pth` | 第二阶段最佳模型权重。 |
| `XL_phase2_last.pth` / `AXL_phase2_last.pth` | 第二阶段最后一个 epoch 的模型权重。 |
| `vae_training_3d_spread.log` | 训练日志。 |
| `training_curves_XL_phase1.png` 等 | 训练损失曲线。 |

