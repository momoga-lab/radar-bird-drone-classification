# 雷达微多普勒谱图的鸟类与无人机识别

输入一张由雷达采集的 512 × 80 微多普勒谱图，输出鸟类或无人机及两个类别的概率。横轴是时间，纵轴是多普勒频率。项目比较纯谱图卷积神经网络（CNN）的结构，并研究原图波动特征对分类和推理成本的影响。

## 安装和预测

需要 Git、Python 3.11 或更新版。用 CPU 即可完成单图预测和开发集评分。有可用 NVIDIA CUDA 的环境可在相应命令中添加 `--device cuda`。历史权重使用 PyTorch 2.11.0+cu128。

```shell
git clone https://github.com/momoga-lab/radar-bird-drone-classification.git
cd radar-bird-drone-classification
python -m venv .venv
```

Windows PowerShell 激活环境的命令是 `.\.venv\Scripts\Activate.ps1`。Linux 或 macOS 可用 `source .venv/bin/activate`。接下来的命令均在仓库根目录运行。需要 CUDA 时可先按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 安装适合本机的版本。

```shell
python -m pip install -e .
python -m radar_classifier download
python -m radar_classifier predict --member bird/Bald_Eagle__10_24GHz.mat
```

下载命令从 MathWorks 官方地址获取约 141 MB 的 ZIP 文件，校验 SHA-256，存到 `data/raw/`。如已下载，可直接把官方 ZIP 放到 `data/raw/droneBirdSpectrogramDataset.zip`，或在命令中使用 `--archive 路径`。无需解压。预测示例使用训练好的三层 CNN 加标准差模型，输出 `prediction` 和 `probabilities`。标签 `bird` 表示鸟，`drone` 表示无人机。示例权重用全部 348 张开发图训练，适合展示调用流程。分折评价使用各折的专用权重和标准化参数。

## 用现有权重复现开发集结果

每折挑出指定鸟种和机型作为验证对象，其余开发组用于训练。四组共有 348 张开发图，验证组大小为 71、100、91、86。宏平均 F1（Macro-F1）先分别计算鸟和无人机的 F1，再让两类等权平均。下列结果先对同一折的三次训练取均值，再让四个验证组等权。

```shell
python -m radar_classifier evaluate kernel --output artifacts/kernel
python -m radar_classifier evaluate time --output artifacts/time
python -m radar_classifier evaluate pooling --output artifacts/pooling
python -m radar_classifier evaluate depth --output artifacts/depth
python -m radar_classifier evaluate compensation --output artifacts/compensation
python -m radar_classifier evaluate compression --output artifacts/compression
python -m radar_classifier evaluate spread --output artifacts/spread
```

| 实验 | 四折 Macro-F1 参考结果 |
|---|---|
| 首层卷积核 | `3x3` 94.72%，`5x3` 94.93%，`3x5` 96.66% |
| 最后卷积层的时间位置 | 10 格 96.66%，20 格 96.15%，40 格 96.45% |
| 池化 | 平均 96.53%，最大 88.97%，等权混合 92.49% |
| 深度 | 旧两层 94.19%，三层 96.66%，四层 88.23% |
| 旧两层补偿 | 同轮旧两层从额外特征置零的 93.98% 升至加标准差（Std）和四分位距（IQR）的 98.82%。同轮三层分别是 96.66% 与 98.94% |
| 窄两层特征补偿 | 三层纯谱图 A 为 96.66%，窄两层纯谱图 B 为 94.60%，窄两层加 Std 的 C 为 98.02% |
| 原三层特征消融 | 额外特征置零 96.663%，仅 Std 98.939%，仅 IQR 97.136%，两者 98.944% |

评价命令重新读取每折验证样本，生成 `summary.csv`、逐折逐种子指标及逐图类别概率。每次选择一个新的输出目录即可并排比较运行。可用 `--variant`、`--fold` 和 `--seed` 缩小范围。例如，`python -m radar_classifier evaluate compression --variant c --output artifacts/c-score` 只复算 C 的四折成绩。C 的 12 份第 20 轮权重位于 `checkpoints/narrow-std/`，每折的图像和 Std 标准化参数与各折权重存放在一起。数据划分见 `data/splits/`。

### 波动干预和单图效率

```shell
python -m radar_classifier diagnose --device cuda --output artifacts/diagnostics
python -m radar_classifier benchmark --device cuda --output artifacts/timing
```

- `diagnose` 固定 A、B 权重，把每张图纵向分为 16 个频带。每次只将一个频带的逐频点时间残差乘以 0.5 或 1.5，保留其时间均值。覆盖 348 张图、两个模型、三个种子和 16 带，共 33,408 组双向配对。历史结果中全部满足缩小波动时无人机概率上升、放大时下降。程序生成逐图、分组、翻转及方向统计。支持用 `--device cpu` 运行。
- `benchmark` 为每折加载训练好的 A、B、C 和各自的标准化参数。结果中的 `c` 将谱图和 Std 分开上传，`c-packed` 将它们合并成一次上传。两条路径共用同一份 C 权重，计时前逐图校验输入和分类分数。纯前向从输入已在显卡开始，端到端从已解码的 dB 图开始，计入预处理、实时 Std、传输和同步返回类别。
- 默认六轮，三个种子各两轮。`--rounds 1` 以种子 2026 试运行。`summary.csv` 汇总中位耗时、第 90 百分位和 CUDA 峰值显存。峰值在只加载一份模型、预热后逐图测量。`--device cpu` 可用于检查流程。历史 RTX 3060 Laptop GPU 上，四条路径的端到端中位耗时依次为 A 2.6815、B 2.4278、C 分开上传 3.0197、C 合并上传 2.9810 ms。同机对应峰值为 9.654、9.634、9.636、9.636 MiB。本机耗时取决于设备与运行负载。

## 从头训练

```shell
python -m radar_classifier train depth --variant depth-3 --fold 1 --seed 2026 --device cuda --output artifacts/train-example
python -m radar_classifier train compensation --device cuda --output artifacts/train-compensation
python -m radar_classifier train narrow --device cuda --output artifacts/train-narrow
python -m radar_classifier train compression --variant c --device cuda --output artifacts/train-c
```

第一条命令训练一个模型，其余命令按配置展开四折和三个随机种子。固定 20 轮、批量 16、AdamW，以及按训练侧类别频数加权的交叉熵。标准化在每折训练侧拟合。C 用与 B 相同的种子初始化图像分支和打乱样本，额外拟合 Std 分支。C 的 `training.json` 记录每轮加权训练损失、训练集评价损失与 F1，以及验证损失与 F1。CPU 可运行同一协议。重新训练的具体数值会受 PyTorch 和硬件影响，复核归档成绩时使用 `evaluate`。

## 数据与代码来源

谱图由圣安德鲁斯大学团队采集，MathWorks 发布。仓库从其已生成的 MAT 谱图开始。固定目标分组、数据读取与预处理、模型对照、Std/IQR 融合、训练评估及逐带诊断是本课程项目实现的内容。开发集与历史留出集按目标分开，本仓库运行入口使用固定开发成员。详见[官方数据说明](https://www.mathworks.com/help/radar/ug/novel-drone-and-bird-micro-doppler-dataset-for-pattern-discovery-and-machine-learning.html)。
