# 基于传统特征与卷积神经网络融合的图像检索系统

本项目为《智能信息处理》课程设计完整工程实现，面向“以图搜图”（Content-Based Image Retrieval, CBIR）场景，系统性地构建了**数据清洗与预处理、传统手工特征提取、预训练与微调卷积神经网络（CNN）深度特征提取、特征级与分数级多模态融合、多种距离度量与 Faiss 近似最近邻检索加速、定量评估基准测试、可视化分析与交互式 Streamlit Web 演示界面**的端到端图像检索平台。

---

## 1. 核心特性与工程亮点

- **严谨的数据清洗与防泄露划分**：基于 CIFAR-10 数据集（原始 60,000 张图像），执行图像完整性检验、低方差/纯色异常样本过滤与 MD5 精确去重，再经分层采样构建 **20,000 张**平衡样本集（10 类 × 2,000 张），严格按 **80% 数据库集（Gallery，16,000 张） / 20% 查询集（Query，4,000 张）**分层划分。所有需要拟合的模块（ORB 视觉词典、PCA 降维矩阵、ResNet-50 领域微调模型）均**严格仅在 Gallery 内部拟合**，彻底杜绝数据泄露。
- **三类传统图像特征全覆盖**：
  - `color_hist`：全局 HSV 直方图 + $`2 \times 2`$ 空间网格 HSV 直方图 + RGB 通道直方图（$`L_2`$ 归一化）
  - `lbp`：多尺度统一局部二值模式（Uniform LBP，$`P=8, R=1`$ 与 $`P=16, R=2`$，全局 + $`2 \times 2`$ 空间分块）
  - `orb_bovw`：ORB 关键点描述子 + Gallery 拟合的 MiniBatch K-Means（256 视觉词）+ TF-IDF 视觉词袋特征
  - `trad_combined`：三类 $`L_2`$ 归一化传统特征融合向量
- **多层级 CNN 深度特征与 GPU 微调**：
  - ImageNet 预训练 `ResNet-18`（512 维）与 `ResNet-50`（2048 维）全局平均池化（GAP）特征
  - Gallery 拟合的 PCA 降维特征：`resnet50_pca256`（256 维）、`resnet50_pca128`（128 维）
  - 基于 **NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存）** 在 Gallery 内部（90%/10% 训练/验证划分）微调的领域自适应 `ResNet-50`（`resnet50_ft` 与 `resnet50_ft_pca256`）
- **特征级与分数级双融合策略**：
  - **特征级融合（Feature-level Fusion）**：加权拼接 $`\text{Norm}([\sqrt{1-\alpha}\,\hat{\mathbf{f}}_{\text{trad}};\, \sqrt{\alpha}\,\hat{\mathbf{f}}_{\text{cnn}}])`$
  - **分数级融合（Score-level Fusion）**：单查询尺度归一化后加权融合 $`S_{\text{final}} = \alpha \tilde{S}_{\text{cnn}} + (1-\alpha)\tilde{S}_{\text{trad}}`$
- **多距离度量与 Faiss 检索引擎**：同时支持余弦相似度（Cosine）、欧氏距离（Euclidean）、曼哈顿距离（Manhattan），并提供暴力穷举（Brute-Force）与 Faiss `FlatIP` / `IVF-Flat` / `HNSW` 索引性能对比。
- **全方位定量评估与可视化交付**：自动评估 Precision@K、Recall@K、mAP、融合权重 $`\alpha`$ 曲线、10 类别精细对比、4 种图像增强扰动鲁棒性实验及典型成功/失败案例；提供 **Jupyter Notebook 交互演示**、**Streamlit Web 应用**与 **Markdown/Word 课程设计报告**。

---

## 2. 项目目录结构

```text
智能信息处理期末/
├── pyproject.toml                  # uv 项目元数据与 Python 3.12 依赖配置
├── .python-version                 # 锁定 Python 3.12 运行环境
├── README.md                       # 项目说明与运行手册（本文件）
├── configs/
│   └── config.yaml                 # 全局路径、数据划分、特征、微调与实验超参数配置
├── src/
│   └── img_retrieval/              # 核心源码包（src-layout）
│       ├── __init__.py
│       ├── config.py               # YAML 配置加载与路径解析器
│       ├── data/
│       │   ├── dataset.py          # CIFAR-10 下载、清洗、去重与 80/20 分层划分
│       │   └── preprocess.py       # 尺寸归一化、色彩空间转换、几何/像素增强与鲁棒性扰动
│       ├── features/
│       │   ├── traditional.py      # 颜色直方图、LBP 纹理、ORB+BoVW 提取器
│       │   └── deep.py             # ResNet-18/50 深度特征提取、GPU 微调与 PCA 降维
│       ├── retrieval/
│       │   ├── metrics.py          # 余弦/欧氏/曼哈顿度量与 Brute-Force / Faiss 检索引擎
│       │   ├── fusion.py           # 特征级与分数级多特征融合策略
│       │   └── evaluator.py        # 向量化 Precision@K / Recall@K / mAP 批量评估模块
│       └── viz/
│           └── plots.py            # 中文字体自适应与论文级 300-DPI 实验图表绘制
├── scripts/
│   ├── 01_prepare_data.py          # 步骤 1：数据集下载、清洗、去重与划分
│   ├── 02_extract_traditional.py   # 步骤 2：传统特征批量提取与词典保存
│   ├── 03_extract_deep.py          # 步骤 3：预训练 CNN 提取、RTX 4060 GPU 微调与 PCA 拟合
│   ├── 04_run_experiments.py       # 步骤 4：主对比、α 曲线、距离、类别、Faiss 与鲁棒性实验
│   ├── 05_generate_figures.py      # 步骤 5：生成全部实验图表与典型案例可视化
│   └── export_report_docx.py       # 步骤 6：将 Markdown 报告自动导出为排版规范的 Word 文档
├── app/
│   └── streamlit_app.py            # 交互式以图搜图 Web 演示界面（支持上传与实时检索）
├── notebooks/
│   └── retrieval_demo.ipynb        # Jupyter Notebook 完整检索演示与可视化分析
├── data/
│   ├── raw/                        # 原始 CIFAR-10 下载缓存
│   └── processed/                  # 清洗后的 dataset.npz 与 cleaning_report.json
├── artifacts/
│   ├── features/                   # 各类特征矩阵 (.npz)
│   ├── codebooks/                  # ORB BoVW 视觉词典 (.joblib)
│   ├── pca/                        # PCA 降维模型 (.joblib)
│   └── models/                     # 微调 ResNet-50 权重 (.pt) 与训练历史 (.json)
├── outputs/
│   ├── metrics/                    # 全部定量评估 CSV / JSON 结果文件
│   └── figures/                    # 300-DPI 高清实验图表与案例截图 (.png)
├── report/
│   ├── 课程设计报告.md             # 完整课程设计分析报告（Markdown 源文件）
│   └── 课程设计报告.docx           # 自动生成的标准格式 Word 报告（可提交版本）
└── tests/
    └── test_pipeline.py            # 数据防泄露、数学指标、检索与产物完整性自动化测试
```

---

## 3. 环境配置（`uv` + Python 3.12）

本项目统一采用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 虚拟环境与依赖锁定，避免手工 `pip` 版本冲突。

### 3.1 安装 `uv` 与同步本地依赖

```bash
# 1. 如未安装 uv（Windows PowerShell）
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. 进入项目根目录并按 pyproject.toml 同步 Python 3.12 环境与全部依赖
uv sync
```

核心依赖包括：`torch`、`torchvision`、`opencv-python-headless`、`scikit-image`、`scikit-learn`、`faiss-cpu`、`numpy`、`scipy`、`pandas`、`matplotlib`、`seaborn`、`streamlit`、`jupyter`、`nbconvert`、`python-docx`、`pytest`、`pyyaml`、`joblib`、`tqdm`。

### 3.2 NVIDIA GPU 训练与特征提取说明

- 本项目的 `pyproject.toml` 已内置平台感知的 PyTorch 索引源配置，并支持 CUDA 12.8（`cu128`）GPU 加速与 CPU 回退。
- 本实验实际硬件分工如下：数据清洗与传统特征提取在 20 核 Ubuntu Linux 主机上多进程并行完成（11.48 s）；全量 ResNet-18/50 深度特征提取、PCA 降维及 15 轮 Gallery 内部 ResNet-50 微调在本地 **NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存，CUDA 12.8，PyTorch 2.9.1+cu128，`bfloat16` AMP）** 上完成（总微调耗时 819.72 s）。可通过以下命令确认 CUDA 环境就绪：

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

- 代码中默认设置 `device="auto"`，检测到 CUDA 设备时自动启用混合精度（AMP `bf16`/`fp16`）加速训练与推理；如使用远程 GPU 节点执行提取任务，请通过标准 SSH 密钥或环境变量管理认证凭据，切勿将任何主机密码硬编码进仓库文件。

---

## 4. 端到端运行步骤

在项目根目录下按顺序执行以下脚本即可完整复现从原始数据到报告导出的全部流程：

### 步骤 1：数据准备、清洗与划分

下载 CIFAR-10 数据集，执行图像完整性校验、低方差过滤与 MD5 精确去重，分层抽样 20,000 张图像并按 80% / 20% 划分为 Gallery（16,000）与 Query（4,000），输出 `data/processed/dataset.npz` 与 `data/processed/cleaning_report.json`。

```bash
uv run python scripts/01_prepare_data.py
```

### 步骤 2：传统图像特征批量提取

将图像统一缩放至 `128×128`，并行提取 `color_hist`、`lbp`、`orb_bovw` 及 `trad_combined` 四组特征并保存至 `artifacts/features/`，同时将 Gallery 上拟合的 ORB 视觉词典保存至 `artifacts/codebooks/orb_bovw.joblib`。

```bash
uv run python scripts/02_extract_traditional.py
```

### 步骤 3：CNN 深度特征提取与 ResNet-50 微调

使用 ImageNet 预训练 `ResNet-18` 与 `ResNet-50` 提取全局平均池化特征，在 Gallery 上拟合 PCA（256 维 / 128 维），并在 NVIDIA GeForce RTX 4060 Laptop GPU 上严格基于 Gallery 内部划分微调 `ResNet-50`（保存权重 `artifacts/models/resnet50_ft.pt` 与训练日志 `artifacts/models/resnet50_ft_history.json`）。

```bash
uv run python scripts/03_extract_deep.py
```

### 步骤 4：全量定量检索实验与基准测试

运行主对比实验、融合权重 $`\alpha`$ 扫描、三种距离度量对比、10 类别细粒度分析、Brute-Force 与 Faiss 索引加速测试、4 种图像扰动鲁棒性实验及典型检索案例筛选，输出全部结果至 `outputs/metrics/`。

```bash
uv run python scripts/04_run_experiments.py
```

### 步骤 5：生成实验图表

自动配置中文字体并生成全部 300-DPI 高清实验图表与检索案例图至 `outputs/figures/`。

```bash
uv run python scripts/05_generate_figures.py
```

### 步骤 6：导出标准格式 Word 课程设计报告

将 `report/课程设计报告.md` 自动转换为带封面、目录域、三线表、矢量级系统架构图与高清实验插图的 `report/课程设计报告.docx`：

```bash
uv run python scripts/export_report_docx.py --strict
```

---

## 5. 交互式演示与 Notebook 使用

### 5.1 启动 Streamlit Web 图像检索应用

```bash
uv run streamlit run app/streamlit_app.py
```

启动后在浏览器访问 `http://localhost:8501`，应用包含三大模块：
1. **以图搜图检索演示**：支持从 Query 测试集按类别抽取或本地上传自定义 PNG/JPG 图像；实时切换 9 种特征/融合模式、调节融合权重 $`\alpha`$、选择余弦/欧氏/曼哈顿距离及 Brute-Force / Faiss 后端，并支持“传统 vs CNN vs 融合”同屏横向对比。
2. **预处理与数据增强实验室**：交互展示尺寸缩放、RGB/HSV 色彩通道分解、几何增强（旋转、翻转、缩放）与像素增强（高斯噪声、模糊、对比度拉伸）效果。
3. **定量实验分析看板**：直接浏览全部实验指标表与可视化分析图表，便于课程答辩展示。

### 5.2 运行与查看 Jupyter Notebook 演示

```bash
# 方式 A：交互式打开 Jupyter Lab
uv run jupyter lab notebooks/retrieval_demo.ipynb

# 方式 B：命令行无头执行并保存全部图表与输出
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/retrieval_demo.ipynb
```

---

## 6. 自动化测试与质量校验

运行 `pytest` 验证数据清洗无泄露、特征维度与 $`L_2`$ 归一化精度、检索度量数学正确性及融合逻辑：

```bash
uv run pytest -v
```

---

## 7. 核心实验结果速览

全部定量指标均在 **16,000 张 Gallery / 4,000 张 Query**（CIFAR-10 均衡 10 类、余弦相似度、零泄露划分）上实测获得，数据来源 `outputs/metrics/main_comparison.csv`：

| 检索方案 | 特征维度 | Precision@1 | Precision@5 | Precision@10 | Recall@10 | mAP@10 | mAP | 平均查询延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 颜色直方图 (`color_hist`) | 864 | 0.3178 | 0.2617 | 0.2453 | 0.0015 | 0.1441 | 0.1374 | 1.065 |
| 多尺度 LBP (`lbp`) | 140 | 0.2678 | 0.2539 | 0.2449 | 0.0015 | 0.1392 | 0.1425 | 0.204 |
| ORB + BoVW (`orb_bovw`) | 256 | 0.1743 | 0.1573 | 0.1510 | 0.0009 | 0.0686 | 0.1127 | 0.322 |
| 传统融合特征 (`trad_combined`) | 1260 | 0.3308 | 0.2815 | 0.2628 | 0.0016 | 0.1573 | 0.1402 | 1.568 |
| 预训练 ResNet-18 (`resnet18`) | 512 | 0.7863 | 0.7513 | 0.7268 | 0.0045 | 0.6523 | 0.3849 | 0.620 |
| 预训练 ResNet-50 (`resnet50`) | 2048 | 0.8295 | 0.8027 | 0.7852 | 0.0049 | 0.7245 | 0.4566 | 3.023 |
| 预训练 ResNet-50 + PCA (`resnet50_pca256`) | 256 | 0.8375 | 0.8098 | 0.7945 | 0.0050 | 0.7381 | 0.4981 | 0.267 |
| 预训练 ResNet-50 + PCA (`resnet50_pca128`) | 128 | 0.8338 | 0.8062 | 0.7926 | 0.0050 | 0.7352 | 0.5017 | 0.200 |
| 微调 ResNet-50 (`resnet50_ft`) | 2048 | 0.9483 | 0.9490 | 0.9495 | 0.0059 | 0.9424 | 0.9580 | 2.930 |
| 微调 ResNet-50 + PCA (`resnet50_ft_pca256`) | 256 | 0.9473 | 0.9501 | **0.9502** | **0.0059** | **0.9434** | **0.9592** | 0.303 |
| 特征级融合（`resnet50 + trad_combined`, $`\alpha=0.9`$） | 3308 | 0.8333 | 0.7999 | 0.7843 | 0.0049 | 0.7231 | 0.4527 | 4.354 |
| 分数级融合（`resnet50 + trad_combined`, $`\alpha=0.9`$） | — | 0.8330 | 0.7984 | 0.7831 | 0.0049 | 0.7218 | 0.4510 | 5.018 |
| 特征级融合（`resnet50_ft + trad_combined`, $`\alpha=0.9`$） | 3308 | 0.9483 | 0.9493 | 0.9498 | 0.0059 | 0.9429 | 0.9579 | 4.271 |
| 分数级融合（`resnet50_ft + trad_combined`, $`\alpha=0.9`$） | — | **0.9490** | 0.9499 | 0.9498 | 0.0059 | 0.9432 | 0.9578 | 4.801 |

> **关键发现**：① PCA 降维兼具“去噪增精 + 降维提速”双重收益（`resnet50_ft_pca256` 取得最高整体 mAP **0.9592**，单次查询仅 **0.303 ms**）；② 在头部排序（Top-K）指标上，微调特征与传统特征融合表现尤为亮眼（$`\alpha=0.3`$ 特征级融合 P@1 达 **0.9540**，$`\alpha=0.5`$ 分数级融合 P@10 达 **0.9521**、mAP@10 达 **0.9475**，均超越纯 `resnet50_ft`）；③ 在 2048 维 `resnet50` 上启用 Faiss `HNSW` 索引可将查询延迟压低至 **0.346 ms**（加速 **8.23×**），同时保持 **99.86%** 的近似 Recall@10。

详细实验数据、消融分析、10 类别性能剖析、鲁棒性评估及检索案例解读请参见完整课程设计报告：[report/课程设计报告.md](report/课程设计报告.md) 与 [report/课程设计报告.docx](report/课程设计报告.docx)。
