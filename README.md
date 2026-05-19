# Ride-Hailing Pickup Point Recommendation Based on Dynamic Pricing and Privacy Protection 

本项目是一个基于时空特征与图神经网络的上车点需求预测与推荐系统。项目主要包含数据处理、锚点构建、时序预测模型训练、推荐结果生成、推荐效果评估以及 Streamlit 可视化 Demo。

## Project Structure

```text
GraduactionProject/
├── README.md
├── requirements.txt
├── .gitignore
├── run_data_pipeline.py
├── train.py
├── model.py
├── dataset.py
├── graph_builder.py
├── recommendation_system.py
├── evaluate_recommendation.py
├── demo_app.py
├── figures_new_pipelines_test/
│   └── tables/
│       ├── table_recommend_top5_detail.csv
│       ├── table_local_recommendation_metrics.csv
│       └── table_global_recommendation_metrics.csv
├── evaluation_results/
│   ├── eval_global_top3.csv
│   ├── eval_global_top5.csv
│   └── eval_local_top5.csv
└── processed_data/
    └── recommend_top5.csv
```

## Features

- 数据处理流水线：网格构建、订单清洗、POI 清洗、Taxi 交通特征构建、GPS 清洗和 anchor 时序数据构建。
- 锚点图构建：根据 anchor 坐标、POI、历史需求等静态特征构建相似性图。
- 需求预测模型：结合 TimesNet 风格时序模块与 GATv2 图注意力模块进行多任务预测。
- 推荐系统：综合预测需求、供需平衡、步行距离、等待时间和预估价格生成 Top-K 上车点推荐。
- 评估与展示：支持推荐结果评估，并提供 Streamlit Demo 页面。

## Environment

建议使用 Python 3.9 或以上版本。

创建并激活虚拟环境：

```bash
python -m venv .venv
.venv\Scripts\activate
```

安装依赖：

```bash
pip install -r requirements.txt
```

如果需要使用 `torch_geometric` 的 GATv2Conv，请根据本机 PyTorch 和 CUDA 版本参考 PyTorch Geometric 官方安装方式安装。没有安装 `torch_geometric` 时，项目中的模型会自动回退到纯 PyTorch 实现。

## Usage

### 1. Run data pipeline

```bash
python run_data_pipeline.py
```

该脚本会按顺序执行训练前的数据处理流程，并在关键输出已存在时默认跳过对应步骤。

### 2. Train model

```bash
python train.py
```

训练完成后，模型权重通常会保存为本地 checkpoint 文件。模型权重文件一般较大，默认不会提交到 GitHub。

### 3. Generate recommendation results

```bash
python recommendation_system.py
```

生成的推荐结果可保存到 `processed_data/recommend_top5.csv`。

### 4. Evaluate recommendation results

```bash
python evaluate_recommendation.py
```

评估结果可输出到 `evaluation_results/` 目录。

### 5. Run Streamlit demo

```bash
streamlit run demo_app.py
```

启动后可在浏览器中查看推荐系统 Demo。

## Data and GitHub Upload Notes

为了避免上传过大的原始数据或敏感数据，`.gitignore` 默认忽略：

- `origin_data/`
- `raw_data/`
- `clean_data/`
- 虚拟环境目录
- 模型权重文件
- 缓存文件

当前保留上传的轻量结果文件包括：

- `processed_data/recommend_top5.csv`
- `evaluation_results/*.csv`
- `figures_new_pipelines_test/tables/*.csv`

## Main Files

- `run_data_pipeline.py`: 一键运行数据处理流程。
- `dataset.py`: 构建训练用时序数据、静态特征和滑动窗口数据集。
- `graph_builder.py`: 构建 anchor 相似性图。
- `model.py`: 定义 TimesNet + GATv2 预测模型。
- `train.py`: 模型训练入口。
- `recommendation_system.py`: 上车点推荐逻辑。
- `evaluate_recommendation.py`: 推荐结果评估。
- `demo_app.py`: Streamlit 可视化 Demo。

## 项目声明
项目名称： 基于动态价格与隐私保护的网约车上车点推荐

项目作者： Chen Shulin

作者单位： 暨南大学网络空间安全专业

开发语言： Python

核心框架： PyTorch、Streamlit、Pandas、NumPy、Scikit-learn

核心技术： 多源交通数据清洗、北京四环区域网格划分、DBSCAN 上车锚点识别、锚点时序特征构建、图神经网络、需求预测、供需状态预测、Top-K 上车点推荐、k-匿名隐私保护


