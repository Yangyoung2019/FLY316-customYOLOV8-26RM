# FLY316-cousomYOLOV8-26RM
实现了基于YOLOV8的自定义神经网络，此开源提供训练权重和神经网络编写、训练代码，装甲板识别采用上海交通大学格式，Tenser扩展到16 个候选 × 21 维，注意不能兼容深圳大学部署（见README)。缺少复杂场景数据集，当前权重小数据集训练结果，仅供参考。

Fly316_armordet 一次前向同时预测每块灯板的 **四个角点（LT / LB / RB / RT）**、**整板有效性**、**图案 ID（0–7）** 和 **灯带颜色（蓝 / 红 / 灰 / 紫）**。网络使用 PyTorch 实现，复用了 Ultralytics 的基础卷积模块，检测头、候选区域采样、整板识别分支、灯带取色、损失函数和推理后处理均针对灯板几何结构与发光特性重新设计，**不是标准 YOLO 的训练脚本或权重**。


| 项目 | 内容 |
| --- | --- |
| 版本 | v1.0.0 |
| 输入 | RGB 图像，等比缩放 + 灰边填充到 640×640，归一化到 [0, 1] |
| 输出 | 16 个候选 × 21 维（4 角点 × 2 坐标 + 目标置信度 + 4 类颜色 + 8 类图案） |
| 依赖 | Python ≥ 3.10、PyTorch ≥ 2.5、torchvision ≥ 0.20、ultralytics 8.4.190、Pillow、numpy、opencv-python、onnx |

![双画面对照示例](docs/demo_comparison.png)

---

## 与标准 YOLO 的主要差异

### 1. 总体对比

| 维度 | 标准 YOLO（以 Ultralytics YOLOv8 为例） | Fly316_armordet |
| --- | --- | --- |
| 检测目标 | 轴对齐矩形框 `(cx, cy, w, h)` + 目标类别 | 有序四边形 4 个角点 `LT, LB, RB, RT` + 目标置信度 + 整板有效性 |
| 类别属性 | 单一类别头（分类任务） | 两个独立属性头：图案 0–7（8 类）、灯带颜色 0–3（4 类） |
| 标签格式 | `class cx cy w h` | 每行 10 列：8 个归一化角点坐标 + 图案 ID + 颜色 ID；空 TXT 为背景图 |
| 检测头 | Anchor-free 解耦头，多尺度 stride 8/16/32 | stride-8 整板候选头（P3 + 上采样 P4），回归中心点、宽高、objectness |
| 区域识别 | 按预测框裁剪后做整图分类 | 候选框按比例外扩后，用 `grid_sample` 无仿射矫正地裁剪 40×48 整板图，各分支共享；角点分支再输出 4 张 20×24 角点热图；颜色分支沿两条灯带法线采样后独立分类 |
| 后处理 | 置信度阈值 + NMS | 置信度阈值 + 角点越界 / 凸性 / 顺时针角序校验 + 外接框 IoU 0.5 NMS + 按左/上坐标排序；Python 与 C++ 两套实现逐项一致 |
| 输出张量 | `[B, 4+C, 8400]` 等，随输入尺寸变化 | 固定 16 个候选 × 21 维 `[B, 16, 21]`；部署固定 batch=1 |
| 训练增强 | Mosaic、MixUp、HSV、翻转、缩放等 | 旋转 + 错切（同步变换角点，越界样本跳过）、水平/竖直短运动模糊、曝光增益、灯板局部压暗增广；不使用 Mosaic/MixUp |
| 额外能力 | — | 对比度特征通道、遮挡图案硬负样本、整板有效性判别 |

### 2. 网络结构

文件：[Fly316_armordet/model.py](Fly316_armordet/model.py)、[Fly316_armordet/reader.py](Fly316_armordet/reader.py)、[Fly316_armordet/config.py](Fly316_armordet/config.py)

```text
输入 3×640×640 (RGB, /255)
        │
        ▼
Backbone (P2/P3/P4，复用 ultralytics Conv / C2f / SPPF)
 P2: 3→12→24→24   stride 4
 P3: 24→32→32     stride 8
 P4: 32→64→64→SPPF stride 16
        │
        ▼ BoardDetector (stride 8)
 concat(P3, 2×上采样(P4)) → Conv(96→64) → C2f(64→64) → Conv2d(64→5)
 输出每个网格：objectness logit + 中心偏移(dx,dy) + 对数宽高(dw,dh)
 经 3×3 局部峰值优先排序，取 16 个候选框
        │
        ├──► 外扩框：左右各 +18% 宽，上下各 +(pattern_margin=0.5) 高
        │    20×24 网格双线性采样为 40×48 RGB 整板图
        │          │
        │          ├─► (可选) symbol_contrast 对比度通道（中央 28×20 区域标准化）
        │          ├─► BoardReader → 整板有效性 logit + 96 维 layout 特征 → 图案 8 类
        │          └─► 角点热图分支（4×20×24）→ softmax 期望坐标 → LT/LB/RB/RT
        │
        └──► 灯带采样分支（颜色）
             沿左右灯带 20%–80% 长度取 16 行，每行沿法线取 11 点（含内外光晕）
             按亮度 × 色度² 加权统计 RGB、饱和度、亮度 → 每侧 5 维，共 10 维
             → MLP 10→32(SiLU)→4 → sigmoid 颜色分数

输出：每候选 21 维 [8 角点坐标, 1 目标 logit, 4 颜色分数, 8 图案分数]
```

核心设计要点：

- **整板候选 + 共享裁剪**：`BoardDetector` 在 stride-8 网格上预测中心偏移、对数宽高和 objectness；只排序不决定有效性，由 `BoardReader` 判断整板是否有效。候选窗口左右外扩 18%、上下外扩 `pattern_margin`（默认 0.5），直接采样为 40×48 图，不做透视矫正，保留倾斜与透视关系。
- **整板识别分支 `BoardReader`**：输入 40×48 RGB（可选叠加对比度通道 `symbol_contrast`：取中央 28×20 区域，以均值/标准差归一化并加入 6/255 噪声底，输出有界有符号特征）。`local/context/layout` 卷积与 MLP 产生 96 维 layout 特征，分别输出整板有效性 logit 与 8 类图案分数。
- **角点定位**：4 张 20×24 热图，空间 softmax 后取期望坐标作为 `LT/LB/RB/RT`，训练使用目标位置的双线性邻域峰值损失 + 4×SmoothL1 连续回归。
- **灯带颜色分支**：沿每块灯板左右灯带的 20%–80% 长度取 16 个位置，每个位置沿法线在内外光晕共 11 个点采样；按 `亮度 × 色度²` 加权统计 RGB、饱和度、亮度，每侧 5 维共 10 维，经 MLP `10→32→4` 输出 4 类颜色分数。白色亮芯不参与色相，灰色板保留亮度信号。
- **确定性候选排序**：`proposals()` 用 3×3 最大值池化优先局部峰，并把分数量化后叠加 3×3 网格顺序与全图位置构造唯一 TopK key，保证 PyTorch 与 ONNX Runtime 选出同一批 16 个候选。

### 3. 联合损失与负样本设计

文件：[Fly316_armordet/loss.py](Fly316_armordet/loss.py)

总损失由五部分组成，一次反向传播联合优化检测、角点、有效性、颜色和图案：

1. **候选框损失**：每块真实灯板取最近的 4 个 stride-8 网格作为正样本，objectness 使用 focal 风格 BCE（`focal × (p−y)²`），中心偏移与对数尺寸使用 SmoothL1；损失 = 分类 + 3 × 框回归。
2. **整板有效性损失**：正样本裁剪 `softplus(−v)`、负样本裁剪 `softplus(v)`。
3. **负样本挖掘**：
   - 从候选框中选取与所有真实灯板区域均不相交的背景窗口，每张图最多 4 个（含无标注背景图），避免负样本淹没正样本；
   - 训练时把正样本裁剪的中央图案区域羽化遮挡（`_without_pattern`，保留两侧灯带）作为**硬负样本**，迫使有效性头依赖图案与整体结构而不是只看灯带。
4. **角点损失**：在 20×24 热图上以目标位置的双线性邻域权重做峰值监督，并对 softmax 期望坐标加 4 倍 SmoothL1（β=0.03）。
5. **属性损失**：颜色 4 类、图案 8 类均使用 multi-label BCE（one-hot 目标，sigmoid + argmax 解码）。训练时颜色采样用的角点：角点预测误差（detach 后）小于裁剪尺寸 6% 时使用**预测角点**，否则使用带 1.5% 抖动的真实角点，让颜色头适应推理时的角点误差。

### 4. 训练设置与数据增强

文件：[Fly316_armordet/training.py](Fly316_armordet/training.py)、[Fly316_armordet/data.py](Fly316_armordet/data.py)

- **预处理**：原图任意分辨率 → 等比缩放到最长边 640 → 用 (114,114,114) 灰边填充为 640×640 → 转 float /255；标注坐标同步变换。不同分辨率 / 长宽比图片可以直接混合训练。
- **图像增广**（训练期）：
  - 以 50% 概率做旋转（±0.21 rad）和错切（±0.10）联合变换，角点同步变换并跳过越界样本；
  - 12% 图像水平 1×5 均值模糊、8% 图像竖直 3×1 均值模糊（模拟运动拖影）；
  - 亮度增益均匀分布 U(0.75, 1.25)；
  - `augment_illumination`：30% 的正/负裁剪样本压暗阴影（保留亮灯芯），暗部强度随中央图案已有对比度自适应，并叠加 ≤0.06 灰雾与 1.5/255 高斯噪声（针对暗光与低对比度场景）。
- **优化器**：AdamW（weight_decay=0.001），4 组参数使用不同学习率：

  | 参数组 | 从头训练 | 权重微调 |
  | --- | ---: | ---: |
  | Backbone P2/P3/P4 | 0.003 | 0.00045 |
  | 候选检测头 | 0.003 | 0.00045 |
  | Reader 分支 | 0.002 | 0.0008 |
  | 颜色 MLP | 0.006 | 0.001 |

  余弦退火到 0.00015，梯度裁剪 10；按验证损失保存最优 `best.pt`，支持 `--patience` 早停；checkpoint 内保存 `format`、`pattern_margin`、`symbol_contrast`、`initialization` 等元数据。
- **权重兼容性**：`load_model` 同时识别新格式名 `Fly316_armordet` 和旧权重元数据 `fly316-v2`；仅含 RGB 的旧权重微调时，自动将对比度通道卷积核补零扩展，初始预测与原权重一致。
- **数据集划分**：`Fly316_armordet/fly316.py` 内置固定种子 42 的划分规则：编号 ≥005636 的连续视频帧全部放入训练集，其余按图案、颜色及 8 个归一化角点距离 ≤0.003 分组打散，得到 train/val/test = 7,221 / 902 / 902 张（15,560 个有效灯板）。

### 5. 推理、解码与 ONNX 部署

文件：[Fly316_armordet/metrics.py](Fly316_armordet/metrics.py)、[Fly316_armordet/inference.py](Fly316_armordet/inference.py)、[Fly316_armordet/postprocess.cpp](Fly316_armordet/postprocess.cpp)

- **解码规则**（Python `decode` 与 C++ `board_postprocess` 一致）：
  1. 所有 21 维有限，且 `sigmoid(candidate[8]) ≥ conf`（默认 0.45）；
  2. 角点坐标按 letterbox 的缩放与补边还原到原图像素，拒绝越界点；
  3. 校验 `LT→LB→RB→RT` 构成图像坐标系下的凸四边形（四个转角同向、首角为左上）；
  4. 对外接矩形做 IoU 阈值 0.5 的 NMS，并按左、上坐标稳定排序；
  5. 颜色取 `candidate[9:13]` 的 argmax（蓝 0、红 1、灰 2、紫 3），图案取 `candidate[13:21]` 的 argmax（0–7）。
- **ONNX 导出**：opset 17，固定输入 `images` float32 `[1,3,640,640]`（RGB 0–1，letterbox 灰边 114/255），输出 `candidates` float32 `[1,16,21]`；`model_props` 中写入预处理、角点顺序、各列含义和采样方式等元信息。
- **视频部署**：[Fly316_armordet/video.py](Fly316_armordet/video.py) 与 [Fly316_armordet/native_video.py](Fly316_armordet/native_video.py) 首次运行自动编译 `postprocess.cpp`（需 `g++`、`pkg-config`、`libopencv-dev`），由 C++ 完成筛选、坐标还原、几何校验、NMS 与绘制。

输出列定义：

| 输出下标（从 0 开始） | 含义 |
| --- | --- |
| 0–7 | LT、LB、RB、RT 的输入像素坐标 `(x, y)`（按轴减补边、除缩放比还原到原图） |
| 8 | 目标原始 logit，`sigmoid` 后与阈值比较，再按外接框 IoU 0.5 做 NMS |
| 9–12 | 4 个已做 `sigmoid` 的颜色分数，argmax：0 蓝、1 红、2 灰、3 紫 |
| 13–20 | 8 个已做 `sigmoid` 的图案分数，argmax：0–7 |

---

## 当前训练数据集分布与视频效果说明

**当前视频的实际检测效果不佳，主要原因来自训练数据集单一、样本不足。** 当前训练数据集（有效全体）的图案与颜色分布如下（9,025 张有效图片，15,560 个有效灯板）：

| 图案 ID | 蓝 | 红 | 灰 | 紫 | 合计 | 占比 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 299 | 1,679 | 129 | 0 | 2,107 | 13.54% |
| 1 | 705 | 294 | 161 | 0 | 1,160 | 7.46% |
| 2 | 451 | 3,699 | 108 | 0 | 4,258 | 27.37% |
| 3 | 1,096 | 3,738 | 241 | 0 | 5,075 | 32.62% |
| 4 | 498 | 695 | 195 | 0 | 1,388 | 8.92% |
| 5 | 1 | 0 | 0 | 0 | 1 | 0.006% |
| 6 | 337 | 468 | 131 | 0 | 936 | 6.02% |
| 7 | 328 | 243 | 54 | 10 | 635 | 4.08% |
| 合计 | 3,715 | 10,816 | 1,019 | 10 | 15,560 | 100% |
| 颜色占比 | 23.88% | 69.51% | 6.55% | 0.064% |  |  |

数据集单一、不足的具体表现：

- 训练集红色灯板占 73.93%，图案 2 和 3 合计占训练集灯板的 64.85%；后段编号 005636 起的三段连续画面占全部灯板标注的 61.60%，且只包含图案 0、2、3，其中红色占 93.32%；
- 拍摄场景估计仅约 40–67 组，同类背景、机位和缩放副本大量重复；
- 稀有类别严重不足：图案 5 全数据集仅 1 例，紫色仅 10 例（且只出现在图案 7），37 张空标注背景图全部位于训练集；
- 验证集、测试集与训练集来自相近拍摄场景，因此如下固定划分指标明显偏高，**不能代表真实视频、新场景、新光照下的泛化能力**。真实视频效果不佳正是数据集分布单一与样本不足所致，后续需补充多场景、多光照、多颜色组合与背景图数据。

---

## 目录结构

```text
.
├── README.md                       # 本文件
├── VERSION                         # v1.0.0
├── CHANGELOG.md                    # 版本记录
├── requirements.txt                # Python 依赖
├── fly316.py                       # 命令行入口：check/train/eval/predict/preview/export/benchmark/video
├── test.py                         # 精简测试程序：用 demo.avi 跑完整推理并输出标注视频
├── demo.avi                        # 测试视频（1440×1080，687 帧）
├── Fly316_armordet/                # ★ 唯一版本的神经网络设置与训练源码（可直接 import）
│   ├── config.py                   #   网络默认设置：INPUT_SIDE=640、角点顺序、颜色、权重路径
│   ├── model.py                    #   Backbone、BoardDetector、Fly316Armordet、load_model
│   ├── reader.py                   #   BoardReader、对比度通道、光照增广、灯带颜色特征
│   ├── loss.py                     #   联合损失、负样本挖掘、遮挡图案硬负样本
│   ├── training.py                 #   训练循环、参数分组、增强、权重微调初始化
│   ├── data.py                     #   letterbox、BoardPhotos、collate
│   ├── annotations.py              #   10 列标注校验与 JPG/JSON 转换
│   ├── fly316.py                   #   数据审计与 train/val/test 划分规则
│   ├── metrics.py                  #   解码、匹配、精确率/召回率/角点误差/光照分组评估
│   ├── inference.py                #   PyTorch/ONNX 推理、ONNX 导出、结果绘制
│   ├── benchmark.py                #   单帧延迟测试（前向 / RGB 到检测结果）
│   ├── preview.py                  #   标注与预测对比预览图
│   ├── video.py                    #   视频播放与导出
│   ├── frame_source.py             #   视频帧读取与缓存
│   ├── native_video.py             #   C++ 后处理编译与调用
│   ├── postprocess.cpp             #   OpenCV C++ 后处理（筛选/坐标还原/NMS/绘制）
│   └── __init__.py                 #   __version__ = "1.0.0"
├── weights/                        # 开源预训练权重
│   ├── Fly316_armordet_best.pt     # PyTorch 权重（含对比度通道）
│   ├── Fly316_armordet_best.onnx   # ONNX 权重（opset 17，[1,3,640,640] → [1,16,21]）
│   └── SHA256SUMS                  # 权重文件校验和
└── docs/
    ├── demo_comparison.png         # 双画面对照截图
    ├── preview_overview.jpg        # 验证集标注/预测对比图（当前权重生成）
    ├── eval_test.json              # 测试集评估结果
    └── eval_val.json               # 验证集评估结果
```

源码文件夹 `Fly316_armordet/` 直接作为 Python 包使用，代码中统一写作 `from Fly316_armordet.model import Fly316Armordet`，**不再需要任何名称转换脚本**。

---

## 快速开始

### 1. 安装环境

Python ≥ 3.10。先按设备安装匹配的 PyTorch / torchvision（CPU 或 CUDA 版本），再安装其余依赖：

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # 按需改为 CUDA 版本
python -m pip install -r requirements.txt
# 可选：ONNX 推理 / 测速
python -m pip install onnxruntime        # CPU；GPU 使用 onnxruntime-gpu
```

### 2. 直接运行视频测试（推荐先跑这个）

仓库自带 `demo.avi` 与权重，在仓库根目录直接运行：

```bash
python test.py                 # 处理全部 687 帧，输出 runs/demo_yolo.mp4
python test.py --limit 60      # 只跑前 60 帧
python test.py --device cuda --weights weights/Fly316_armordet_best.onnx
```

`test.py` 是精简后的唯一测试程序：逐帧读取 `demo.avi`，做 letterbox、模型推理、解码并在原分辨率上绘制角点与属性，最后打印处理帧数、检出灯板数并保存 `runs/demo_yolo.mp4`；若整段视频没有检出任何灯板会返回失败退出码。它只依赖 Python 依赖（无需编译 C++ 后处理）。

### 3. 准备数据集

数据集不随源码仓库分发。请将图片与同名 TXT 放到 `FLY316-dataset/labelmaster/`，或通过 `--data` 指向任意目录（支持 `images/{train,val,test}` + `labels/{train,val,test}` 或扁平 `JPG + TXT` 两种布局）。标注为每行 10 列：

```text
x_LT y_LT x_LB y_LB x_RB y_RB x_RT y_RT pattern_id color_id
```

- 坐标按原图宽、高分别归一化到 [0, 1]，顺序固定为左上 LT、左下 LB、右下 RB、右上 RT（图像坐标系下顺时针）；
- `pattern_id` ∈ 0–7，`color_id` ∈ 0–3（蓝 0、红 1、灰 2、紫 3）；
- 多目标写多行；空 TXT 表示纯背景图。

### 4. 常用命令

```bash
# 校验数据并生成固定划分
python fly316.py check --data FLY316-dataset

# 单图预测（默认权重 weights/Fly316_armordet_best.pt）
python fly316.py predict --image FLY316-dataset/labelmaster/004940.jpg --preview runs/example.jpg
python fly316.py predict --image FLY316-dataset/labelmaster/004940.jpg --raw

# 评估（需数据集）
python fly316.py eval --split test --batch 4 --workers 2 --output runs/test.json

# 测速（PyTorch 或 ONNX）
python fly316.py benchmark --warmup 10 --count 200
python fly316.py benchmark --warmup 10 --count 200 --weights weights/Fly316_armordet_best.onnx --device cuda

# 从头训练
python fly316.py train --scratch --device cuda --side 640 --batch 32 --workers 4 \
  --epochs 40 --patience 10 --output runs/fly316

# 从已有权重微调（输出目录必须是新目录）
python fly316.py train --weights weights/Fly316_armordet_best.pt --device cuda --batch 32 --output runs/fly316_tune

# 生成验证预览图、导出 ONNX
python fly316.py preview --weights weights/Fly316_armordet_best.pt --split val --count 8 --output runs/previews
python fly316.py export --weights weights/Fly316_armordet_best.pt --output runs/Fly316_armordet_best.onnx

# 视频对照 / 导出（C++ 后处理路径，需要 g++、pkg-config、libopencv-dev）
python fly316.py video demo.avi --output runs/demo_yolo.mp4
```

`python fly316.py export` 输出固定 `[1,3,640,640] → [1,16,21]` 的静态 ONNX（opset 17）。

---

## 开源权重与评估结果

### 权重文件

| 文件 | 说明 |
| --- | --- |
| [weights/Fly316_armordet_best.pt](weights/Fly316_armordet_best.pt) | Fly316_armordet PyTorch 权重，含对比度通道（`symbol_contrast=True`），第 35 轮最优（计划 40 轮，batch 32，seed 42，`pattern_margin=0.5`）；元数据格式为兼容字段 `fly316-v2` |
| [weights/Fly316_armordet_best.onnx](weights/Fly316_armordet_best.onnx) | 由上述权重导出的 ONNX（opset 17，493 个节点，固定 `[1,3,640,640] → [1,16,21]`） |
| [weights/SHA256SUMS](weights/SHA256SUMS) | 两个权重文件的 SHA-256 校验和 |

### 固定划分测试集结果

测试集 902 张图 / 1,200 个灯板，640×640 输入，目标置信度 0.45，外接框 IoU 0.5 一对一匹配；完整结果见 [docs/eval_test.json](docs/eval_test.json) 与 [docs/eval_val.json](docs/eval_val.json)。

| 检出 / 标注 | 误检 | 漏检 | 精确率 | 召回率 | 图案正确率 | 颜色正确率 | 检出且两类都正确 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,182 / 1,200 | 66 | 18 | 94.71% | 98.50% | 99.92% | 99.49% | 1,175 / 1,200（**97.92%**） |

- 测试集平均角点误差 2.342 px、P95 7.174 px；验证集端到端正确率 96.97%（1,154 / 1,190），平均角点误差 2.375 px。
- 上述指标来自与训练集相近的固定划分，受数据集分布偏斜影响明显；**实际视频效果不佳，原因是训练数据集单一、样本不足**（详见上文数据集分布表及其说明）。

---

## 说明与致谢

- 基础卷积、C2f、SPPF 模块来自 `ultralytics==8.4.190`；检测头、识别分支、损失、训练和部署代码为独立实现。公开发布时请遵守 Ultralytics 的 AGPL-3.0 许可（或改用等价的自研基础模块）。
- 本仓库不包含训练数据集（`FLY316-dataset/` 需自行准备）；`demo.avi`、开源权重和评估结果已随仓库提供。
- 仓库当前未附带回源许可证文件，正式公开或商用前请按需补充 `LICENSE`。
