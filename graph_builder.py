from __future__ import annotations

"""graph_builder.py

根据锚点画像相似性构建空间图结构。

当前图结构不再按经纬度 KNN 连接，而是：
- 从 `anchor_features.csv` 优先读取锚点坐标、POI、历史需求等静态画像；
- 对特征做数值化和标准化；
- 计算锚点之间的余弦相似度；
- 为每个锚点连接相似度最高的若干个锚点；
- 输出 `edge_index`，供 GATv2 或图注意力层使用。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


@dataclass
class GraphConfig:
    """图构建阶段的配置。"""

    project_root: Path
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    feature_csv: Path = Path("processed_data") / "anchor_features.csv"
    top_similar: int = 8
    self_loop: bool = False

    @property
    def anchors_path(self) -> Path:
        """返回基础锚点文件的绝对路径。"""
        return self.project_root / self.anchors_csv

    @property
    def feature_path(self) -> Path:
        """返回锚点静态特征文件的绝对路径。"""
        return self.project_root / self.feature_csv


REQUIRED_BASE_COLUMNS = ["anchor_id", "anchor_lon", "anchor_lat"]
DEFAULT_SIMILARITY_FEATURES = [
    "anchor_lon",
    "anchor_lat",
    "anchor_grid_x",
    "anchor_grid_y",
    "poi_total",
    "poi_commercial_count",
    "poi_residential_count",
    "poi_transport_count",
    "poi_other_count",
    "pickup_cnt_total",
    "pickup_cnt_mean",
    "pickup_cnt_std",
    "pickup_cnt_max",
    "has_taxi_traffic_feature",
]


def _load_anchor_profile_table(cfg: GraphConfig) -> pd.DataFrame:
    """读取用于相似性构图的锚点画像表。"""
    source = cfg.feature_path if cfg.feature_path.exists() else cfg.anchors_path
    if not source.exists():
        raise FileNotFoundError(f"缺少 anchors.csv 或 anchor_features.csv，无法构图: {source}")

    df = pd.read_csv(source)
    missing = [c for c in REQUIRED_BASE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"构图文件缺少必要列: {missing}")

    out = df.copy()
    out["anchor_id"] = out["anchor_id"].astype(str)
    out["anchor_lon"] = pd.to_numeric(out["anchor_lon"], errors="coerce")
    out["anchor_lat"] = pd.to_numeric(out["anchor_lat"], errors="coerce")
    out = out.dropna(subset=["anchor_lon", "anchor_lat"])
    out = out.drop_duplicates(subset=["anchor_id"], keep="first")

    if out.empty:
        raise ValueError("构图锚点画像为空。")
    return out.sort_values("anchor_id").reset_index(drop=True)


def _build_profile_matrix(profile_df: pd.DataFrame) -> np.ndarray:
    """把锚点画像转为标准化后的相似性特征矩阵。"""
    feature_columns = [column for column in DEFAULT_SIMILARITY_FEATURES if column in profile_df.columns]
    if not feature_columns:
        feature_columns = ["anchor_lon", "anchor_lat"]

    features = profile_df[feature_columns].copy()
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    matrix = features.fillna(features.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=np.float32)
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    matrix = (matrix - mean) / np.where(std < 1e-6, 1.0, std)
    row_norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(row_norm, 1e-6)


def _pairwise_cosine_similarity(feature_matrix: np.ndarray) -> np.ndarray:
    """计算锚点画像之间的余弦相似度矩阵。"""
    return feature_matrix @ feature_matrix.T


def build_anchor_similarity_edge_index(
    cfg: GraphConfig,
    anchor_ids: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, List[str]]:
    """构建锚点画像相似性图并输出 `edge_index`。"""
    profile_df = _load_anchor_profile_table(cfg)

    if anchor_ids is not None:
        profile_df = profile_df.set_index("anchor_id").reindex(anchor_ids).reset_index()
        if profile_df[["anchor_lon", "anchor_lat"]].isna().any().any():
            missing_ids = profile_df.loc[
                profile_df[["anchor_lon", "anchor_lat"]].isna().any(axis=1),
                "anchor_id",
            ].tolist()
            raise ValueError(f"以下 anchor_id 缺少画像或坐标，无法构图: {missing_ids[:10]}")
    else:
        anchor_ids = profile_df["anchor_id"].tolist()

    num_nodes = len(anchor_ids)
    if num_nodes < 2:
        raise ValueError("锚点数不足，无法构图。")

    top_k = min(max(1, int(cfg.top_similar)), num_nodes - 1)
    similarity = _pairwise_cosine_similarity(_build_profile_matrix(profile_df))
    np.fill_diagonal(similarity, -np.inf)

    src_nodes: list[int] = []
    dst_nodes: list[int] = []
    for i in range(num_nodes):
        similar_indices = np.argsort(similarity[i])[::-1][:top_k]
        for j in similar_indices:
            src_nodes.append(i)
            dst_nodes.append(int(j))
        if cfg.self_loop:
            src_nodes.append(i)
            dst_nodes.append(i)

    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
    return edge_index, list(anchor_ids)


def build_knn_edge_index(cfg: GraphConfig, anchor_ids: Optional[List[str]] = None) -> Tuple[torch.Tensor, List[str]]:
    """兼容旧调用名，实际构建锚点画像相似性图。"""
    return build_anchor_similarity_edge_index(cfg, anchor_ids)


def summarize_graph(edge_index: torch.Tensor, num_nodes: int) -> dict:
    """生成图结构的简要统计信息。"""
    num_edges = int(edge_index.shape[1])
    avg_degree = float(num_edges / max(num_nodes, 1))
    return {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_out_degree": avg_degree,
    }
