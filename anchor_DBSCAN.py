#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
anchor_DBSCAN.py

基于 3×3 邻域分块的 DBSCAN 上车热点识别。

思路：
1. 读取 `clean_data/OrderData_clean.csv`
2. 识别上车坐标列与起点网格列（`start_grid_x/start_grid_y`）
3. 以每个有订单的网格为中心，取其 3×3 邻域内的点做局部 DBSCAN
4. 只保留“簇质心中心落在当前中心格”的簇，避免邻域重叠导致重复识别
5. 输出：
   - `processed_data/anchors.csv`
   - `processed_data/order_pickup_with_anchor.csv`
   - `processed_data/anchor_neighborhood_stats.csv`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

EARTH_RADIUS_M = 6_371_000


@dataclass(frozen=True)
class Config:
    order_csv: Path = Path("clean_data") / "OrderData_clean.csv"
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    order_with_anchor_csv: Path = Path("processed_data") / "order_pickup_with_anchor.csv"
    neighborhood_stats_csv: Path = Path("processed_data") / "anchor_neighborhood_stats.csv"
    eps_meters: float = 500.0
    min_samples: Optional[int] = None
    min_samples_candidates: tuple[int, ...] = (10, 12, 15, 18, 20) # 候选值
    auto_select_sample_size: int = 20_000
    auto_select_random_state: int = 42

    pickup_lon_col: Optional[str] = None
    pickup_lat_col: Optional[str] = None
    drop_noise_in_order_output: bool = False


def project_root() -> Path:
    return Path(__file__).resolve().parent


def detect_pickup_columns(df: pd.DataFrame, cfg: Config) -> tuple[str, str]:
    if cfg.pickup_lon_col and cfg.pickup_lat_col:
        return cfg.pickup_lon_col, cfg.pickup_lat_col
    for lon_col, lat_col in [("slo", "sla"), ("start_longitude", "start_latitude"), ("pickup_longitude", "pickup_latitude")]:
        if lon_col in df.columns and lat_col in df.columns:
            return lon_col, lat_col
    raise KeyError("无法自动识别上车经纬度列。")


def require_grid_columns(df: pd.DataFrame) -> tuple[str, str]:
    for gx, gy in [("start_grid_x", "start_grid_y"), ("grid_x", "grid_y")]:
        if gx in df.columns and gy in df.columns:
            return gx, gy
    raise KeyError("缺少起点网格列 start_grid_x/start_grid_y。")


def clean_coordinates(df: pd.DataFrame, lon_col: str, lat_col: str, gx_col: str, gy_col: str) -> pd.DataFrame:
    out = df.copy()
    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")
    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out[gx_col] = pd.to_numeric(out[gx_col], errors="coerce")
    out[gy_col] = pd.to_numeric(out[gy_col], errors="coerce")
    out = out[
        out[lon_col].between(115, 118) & out[lat_col].between(39, 41) &
        out[lon_col].notna() & out[lat_col].notna() &
        out[gx_col].notna() & out[gy_col].notna() &
        (out[lon_col] != 0) & (out[lat_col] != 0)
    ].copy()
    out = out.reset_index(drop=False).rename(columns={"index": "source_row_id"})
    out[gx_col] = out[gx_col].astype(int)
    out[gy_col] = out[gy_col].astype(int)
    return out


# 经纬度转弧度，输出形状为（n,2）的二维数组
def to_latlon_radians(df: pd.DataFrame, lon_col: str, lat_col: str) -> np.ndarray:
    return np.column_stack([
        np.deg2rad(df[lat_col].to_numpy(dtype=float)),
        np.deg2rad(df[lon_col].to_numpy(dtype=float)),
    ])


def run_dbscan(latlon_rad: np.ndarray, eps_rad: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine", n_jobs=-1).fit_predict(latlon_rad)

# 聚类结果的统计
def summarize_labels(labels: np.ndarray) -> dict[str, float]:
    n_points = int(labels.size)
    noise_count = int(np.sum(labels == -1))
    valid = labels[labels != -1]
    n_clusters = int(len(np.unique(valid))) if len(valid) else 0
    sizes = pd.Series(valid).value_counts().to_numpy() if len(valid) else np.array([])
    return {
        "n_points": float(n_points),
        "n_clusters": float(n_clusters),
        "noise_count": float(noise_count),
        "noise_frac": float(noise_count / n_points) if n_points else 1.0,
        "non_noise_points": float(n_points - noise_count),
        "median_cluster_size": float(np.median(sizes)) if len(sizes) else 0.0,
        "mean_cluster_size": float(np.mean(sizes)) if len(sizes) else 0.0,
    }

# 给候选的min_samples打分
def score_clustering(stats: dict[str, float]) -> float:
    n = stats["n_points"]
    if n <= 0:
        return -1e9
    coverage = stats["non_noise_points"] / n
    noise_score = max(0.0, 1.0 - abs(stats["noise_frac"] - 0.25) / 0.45) if stats["noise_frac"] <= 0.7 else 0.0
    return 0.7 * coverage + 0.3 * noise_score


def choose_min_samples(latlon_rad: np.ndarray, eps_rad: float, cfg: Config) -> tuple[int, pd.DataFrame]:
    cands = tuple(sorted({int(k) for k in cfg.min_samples_candidates if int(k) > 1}))
    sample = latlon_rad
    if len(latlon_rad) > cfg.auto_select_sample_size:
        rng = np.random.default_rng(cfg.auto_select_random_state)
        idx = np.sort(rng.choice(len(latlon_rad), size=cfg.auto_select_sample_size, replace=False))
        sample = latlon_rad[idx]
    rows, best_k, best_score = [], None, -1e18
    for k in cands:
        labels = run_dbscan(sample, eps_rad, k)
        s = summarize_labels(labels)
        s["min_samples"] = float(k)
        s["score"] = float(score_clustering(s))
        rows.append(s)
        if s["score"] > best_score:
            best_k, best_score = k, s["score"]
    return int(best_k), pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

# 找出某个grid的3*3领域内的点
def neighborhood_mask(df: pd.DataFrame, gx_col: str, gy_col: str, cx: int, cy: int) -> pd.Series:
    return df[gx_col].between(cx - 1, cx + 1) & df[gy_col].between(cy - 1, cy + 1)


def centroid_grid(cluster_df: pd.DataFrame, lon_col: str, lat_col: str, gx_col: str, gy_col: str) -> tuple[int, int]:
    c_lon = float(cluster_df[lon_col].mean())
    c_lat = float(cluster_df[lat_col].mean())
    dist2 = (cluster_df[lon_col] - c_lon) ** 2 + (cluster_df[lat_col] - c_lat) ** 2
    nearest = cluster_df.loc[dist2.idxmin()]
    return int(nearest[gx_col]), int(nearest[gy_col])


def build_anchor_table_from_orders(labeled_orders: pd.DataFrame, lon_col: str, lat_col: str) -> pd.DataFrame:
    valid = labeled_orders[labeled_orders["pickup_anchor_id"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=["anchor_id", "anchor_lon", "anchor_lat", "point_count", "lon_std", "lat_std", "lon_min", "lon_max", "lat_min", "lat_max", "center_grid_x", "center_grid_y"])
    anchors = (
        valid.groupby("pickup_anchor_id", sort=True)
        .agg(
            anchor_lon=(lon_col, "mean"),
            anchor_lat=(lat_col, "mean"),
            point_count=(lon_col, "size"),
            lon_std=(lon_col, "std"),
            lat_std=(lat_col, "std"),
            lon_min=(lon_col, "min"),
            lon_max=(lon_col, "max"),
            lat_min=(lat_col, "min"),
            lat_max=(lat_col, "max"),
            center_grid_x=("assigned_center_grid_x", "first"),
            center_grid_y=("assigned_center_grid_y", "first"),
        )
        .reset_index()
        .rename(columns={"pickup_anchor_id": "anchor_id"})
    )
    anchors[["lon_std", "lat_std"]] = anchors[["lon_std", "lat_std"]].fillna(0.0)
    return anchors.sort_values(["point_count", "anchor_id"], ascending=[False, True]).reset_index(drop=True)


# 对每个grid做3*3邻域的DBSCAN
def run_neighborhood_dbscan(df_clean: pd.DataFrame, lon_col: str, lat_col: str, gx_col: str, gy_col: str, eps_rad: float, min_samples: int):
    out_labels = pd.Series(pd.NA, index=df_clean.index, dtype="object")
    assigned_center_x = pd.Series(pd.NA, index=df_clean.index, dtype="Int64")
    assigned_center_y = pd.Series(pd.NA, index=df_clean.index, dtype="Int64")
    stats_rows, next_id = [], 1
    centers = df_clean[[gx_col, gy_col]].drop_duplicates().sort_values([gy_col, gx_col]).itertuples(index=False, name=None)

    for cx, cy in centers:
        local_df = df_clean[neighborhood_mask(df_clean, gx_col, gy_col, int(cx), int(cy))].copy()
        center_df = local_df[(local_df[gx_col] == cx) & (local_df[gy_col] == cy)].copy()
        if center_df.empty:
            continue
        if len(local_df) < min_samples:
            stats_rows.append({"center_grid_x": cx, "center_grid_y": cy, "local_points": len(local_df), "center_points": len(center_df), "kept_clusters": 0, "noise_frac": 1.0})
            continue

        labels = run_dbscan(to_latlon_radians(local_df, lon_col, lat_col), eps_rad, min_samples)
        local_df = local_df.reset_index().rename(columns={"index": "orig_idx"})
        local_df["cluster_label"] = labels
        kept_clusters = 0

        for cl in sorted(x for x in np.unique(labels) if x != -1):
            cluster_df = local_df[local_df["cluster_label"] == cl].copy()
            center_gx, center_gy = centroid_grid(cluster_df, lon_col, lat_col, gx_col, gy_col)
            if center_gx != cx or center_gy != cy:
                continue
            orig_idx = cluster_df["orig_idx"].to_numpy()
            chosen_idx = orig_idx[out_labels.loc[orig_idx].isna().to_numpy()]
            if len(chosen_idx) < min_samples:
                continue
            anchor_id = f"A{next_id:06d}"
            next_id += 1
            kept_clusters += 1
            out_labels.loc[chosen_idx] = anchor_id
            assigned_center_x.loc[chosen_idx] = int(cx)
            assigned_center_y.loc[chosen_idx] = int(cy)

        s = summarize_labels(labels)
        stats_rows.append({"center_grid_x": cx, "center_grid_y": cy, "local_points": len(local_df), "center_points": len(center_df), "kept_clusters": kept_clusters, "noise_frac": s["noise_frac"]})

    return out_labels, assigned_center_x, assigned_center_y, pd.DataFrame(stats_rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3x3 邻域分块 DBSCAN 上车热点识别")
    p.add_argument("--min-samples", type=int, default=None, help="手动指定 min_samples")
    p.add_argument("--drop-noise", action="store_true", help="在 order_pickup_with_anchor.csv 中删除无 anchor 订单")
    p.add_argument("--lon-col", type=str, default=None, help="手动指定上车经度列")
    p.add_argument("--lat-col", type=str, default=None, help="手动指定上车纬度列")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(min_samples=args.min_samples, pickup_lon_col=args.lon_col, pickup_lat_col=args.lat_col, drop_noise_in_order_output=args.drop_noise)
    root = project_root()
    input_path = root / cfg.order_csv
    anchors_path = root / cfg.anchors_csv
    order_out_path = root / cfg.order_with_anchor_csv
    stats_path = root / cfg.neighborhood_stats_csv
    anchors_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    lon_col, lat_col = detect_pickup_columns(df, cfg)
    gx_col, gy_col = require_grid_columns(df)
    print(f"识别列: lon={lon_col}, lat={lat_col}, gx={gx_col}, gy={gy_col}")

    df_clean = clean_coordinates(df, lon_col, lat_col, gx_col, gy_col)
    print(f"基础清洗后: {len(df)} -> {len(df_clean)}")
    if df_clean.empty:
        raise RuntimeError("清洗后无可用坐标，无法聚类。")

    eps_rad = cfg.eps_meters / EARTH_RADIUS_M
    latlon_rad = to_latlon_radians(df_clean, lon_col, lat_col)
    if cfg.min_samples is None:
        min_samples, report_df = choose_min_samples(latlon_rad, eps_rad, cfg)
        print("自动选参结果:")
        print(report_df[["min_samples", "score", "n_clusters", "noise_frac", "median_cluster_size", "mean_cluster_size"]].to_string(index=False))
        print(f"自动选择 min_samples = {min_samples}")
    else:
        min_samples = cfg.min_samples
        print(f"使用手动指定 min_samples = {min_samples}")

    anchor_ids, assigned_center_x, assigned_center_y, stats_df = run_neighborhood_dbscan(df_clean, lon_col, lat_col, gx_col, gy_col, eps_rad, min_samples)
    labeled_orders = df_clean.copy()
    labeled_orders["pickup_anchor_id"] = anchor_ids.values
    labeled_orders["assigned_center_grid_x"] = assigned_center_x.values
    labeled_orders["assigned_center_grid_y"] = assigned_center_y.values

    if cfg.drop_noise_in_order_output:
        before = len(labeled_orders)
        labeled_orders = labeled_orders[labeled_orders["pickup_anchor_id"].notna()].copy()
        print(f"删除无 anchor 订单: {before - len(labeled_orders)}")

    anchors = build_anchor_table_from_orders(labeled_orders, lon_col, lat_col)
    if anchors.empty:
        raise RuntimeError("3x3 邻域 DBSCAN 未识别出任何 anchor，请调整参数。")

    anchors.to_csv(anchors_path, index=False, encoding="utf-8-sig")
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")
    labeled_orders = labeled_orders.drop(columns=["source_row_id"], errors="ignore")
    labeled_orders.to_csv(order_out_path, index=False, encoding="utf-8-sig")
    print(f"已输出 anchors: {anchors_path} (rows={len(anchors)})")
    print(f"已输出带锚点订单: {order_out_path} (rows={len(labeled_orders)})")
    print(f"已输出邻域统计: {stats_path} (rows={len(stats_df)})")
    print("完成。")


if __name__ == "__main__":
    main()
