# -*- coding: utf-8 -*-
"""
为 DBSCAN 识别出的 anchor 补充特征，输出 `processed_data/anchor_features.csv`。

本脚本主要做 4 件事：
1. 读取 `anchors.csv`，把 anchor 映射到 70×70 网格；
2. 从 `POI_clean.csv` 聚合 grid 级 POI 特征，并关联到 anchor；
3. 从 `taxi_traffic_features_daily.csv` 聚合 grid 级低频交通特征，并关联到 anchor；
4. 若存在 `anchor_ts.csv`，再补充锚点级需求统计特征。

说明：
- POI 特征是按 anchor 所属网格提取的；
- 低频交通特征先按 grid 在所有日期上求均值，再挂到 anchor；
- anchor 所属网格优先使用 `anchors.csv` 中已有的 `center_grid_x/center_grid_y`，
  以保证与前序 anchor 构建阶段保持一致；
- 若不存在中心网格字段或存在缺失，再回退到用 anchor 中心经纬度重新映射网格；
- 需求特征优先从 `anchor_ts.csv` 汇总；若不存在，则回退到
  `order_pickup_with_anchor.csv` 仅统计每个锚点的订单总数。
- 交通特征拼接时优先使用 `(grid_x, grid_y)` 作为稳定键，
  避免不同数据源中的 `grid_id` 编号体系不一致导致整列空值。
- 对 taxi 交通特征额外生成 `has_taxi_traffic_feature` 标记列，
  用于区分“真实 0”和“因为缺失而被后续填补为 0”的情况。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


POI_GROUP_MAP = {
    "餐饮美食": "commercial_consumer",
    "购物消费": "commercial_consumer",
    "金融机构": "commercial_consumer",
    "酒店住宿": "commercial_consumer",
    "生活服务": "commercial_consumer",
    "公司企业": "employment_office",
    "交通设施": "transport_travel",
    "汽车相关": "auto_service",
    "商务住宅": "residential",
    "上午住宅": "residential",
    "科教文化": "education_health_public",
    "医疗保健": "education_health_public",
    "休闲娱乐": "leisure_tourism",
    "旅游景点": "leisure_tourism",
    "运动健身": "sports",
}

POI_GROUP_ORDER = [
    "residential",
    "commercial_consumer",
    "employment_office",
    "transport_travel",
    "education_health_public",
    "leisure_tourism",
    "auto_service",
    "sports",
    "other",
]

TRAFFIC_FEATURE_COLUMNS = [
    "avg_speed_full_car_daily",
    "car_visit_count_daily",
    "dropoff_count_daily",
    "pickup_count_daily",
    "var_speed_full_car_daily",
]


@dataclass(frozen=True)
class Config:
    grid_csv: Path = Path("processed_data") / "beijing_grid_70x70.csv"
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    poi_csv: Path = Path("processed_data") / "POI_clean.csv"
    traffic_daily_csv: Path = Path("processed_data") / "taxi_traffic_features_daily.csv"
    anchor_ts_csv: Path = Path("processed_data") / "anchor_ts.csv"
    order_with_anchor_csv: Path = Path("processed_data") / "order_pickup_with_anchor.csv"
    output_csv: Path = Path("processed_data") / "anchor_features.csv"


def project_root() -> Path:
    """返回当前脚本所在目录，用作项目根目录。"""
    return Path(__file__).resolve().parent


def load_grid(grid_csv: Path):
    """读取北京 70×70 网格文件，并返回坐标映射所需的断点和查找表。"""
    grid_df = pd.read_csv(grid_csv)
    lon_breaks = np.sort(grid_df["minlon"].unique())
    lat_breaks = np.sort(grid_df["maxlat"].unique())[::-1]
    grid_n = len(lon_breaks)
    grid_lookup = grid_df[["grid_id", "grid_x", "grid_y"]].copy()
    return lon_breaks, lat_breaks, grid_n, grid_lookup


def coord_to_grid(lon_s: pd.Series, lat_s: pd.Series, lon_breaks, lat_breaks, grid_n, grid_lookup):
    """将经纬度序列映射为对应的 `grid_x`、`grid_y` 和 `grid_id`。"""
    gx = np.clip(np.searchsorted(lon_breaks, lon_s.values, side="right"), 1, grid_n)
    gy = np.clip(np.searchsorted(-lat_breaks, -lat_s.values, side="right"), 1, grid_n)
    return pd.DataFrame({"grid_x": gx, "grid_y": gy}).merge(grid_lookup, on=["grid_x", "grid_y"], how="left")


def add_anchor_grid(anchors: pd.DataFrame, lon_breaks, lat_breaks, grid_n, grid_lookup) -> pd.DataFrame:
    """优先使用已有中心网格，为每个 anchor 补充所属网格编号及网格坐标字段。"""
    out = anchors.copy()

    if {"center_grid_x", "center_grid_y"}.issubset(out.columns):
        center_lookup = grid_lookup.rename(
            columns={"grid_x": "center_grid_x", "grid_y": "center_grid_y", "grid_id": "anchor_grid_id"}
        )
        out = out.merge(center_lookup, on=["center_grid_x", "center_grid_y"], how="left")
        out["anchor_grid_x"] = out["center_grid_x"]
        out["anchor_grid_y"] = out["center_grid_y"]

        missing_mask = out["anchor_grid_id"].isna()
        if missing_mask.any():
            grid = coord_to_grid(
                out.loc[missing_mask, "anchor_lon"],
                out.loc[missing_mask, "anchor_lat"],
                lon_breaks,
                lat_breaks,
                grid_n,
                grid_lookup,
            )
            out.loc[missing_mask, "anchor_grid_id"] = grid["grid_id"].values
            out.loc[missing_mask, "anchor_grid_x"] = grid["grid_x"].values
            out.loc[missing_mask, "anchor_grid_y"] = grid["grid_y"].values
        return out

    grid = coord_to_grid(out["anchor_lon"], out["anchor_lat"], lon_breaks, lat_breaks, grid_n, grid_lookup)
    out["anchor_grid_id"] = grid["grid_id"].values
    out["anchor_grid_x"] = grid["grid_x"].values
    out["anchor_grid_y"] = grid["grid_y"].values
    return out


def classify_poi_group(big_cat: str) -> str:
    """将 POI 中文大类映射为更适合建模的 8 类功能类别。"""
    return POI_GROUP_MAP.get(str(big_cat).strip(), "other")


def build_poi_grid_features(poi_df: pd.DataFrame) -> pd.DataFrame:
    """按网格聚合 POI 总量、各细分类数量及其占比特征。"""
    df = poi_df.copy()
    df["poi_group"] = df["大类"].map(classify_poi_group)

    total_df = df.groupby("grid_id", as_index=False).size().rename(columns={"size": "poi_total"})
    group_df = (
        df.groupby(["grid_id", "poi_group"], as_index=False)
        .size()
        .pivot(index="grid_id", columns="poi_group", values="size")
        .fillna(0)
        .reset_index()
    )
    group_df.columns.name = None

    for col in POI_GROUP_ORDER:
        if col not in group_df.columns:
            group_df[col] = 0

    out = total_df.merge(group_df, on="grid_id", how="left")

    rename_map = {
        "residential": "poi_residential_count",
        "commercial_consumer": "poi_commercial_consumer_count",
        "employment_office": "poi_employment_office_count",
        "transport_travel": "poi_transport_travel_count",
        "education_health_public": "poi_education_health_public_count",
        "leisure_tourism": "poi_leisure_tourism_count",
        "auto_service": "poi_auto_service_count",
        "sports": "poi_sports_count",
        "other": "poi_other_count",
    }
    out = out.rename(columns=rename_map)

    count_cols = list(rename_map.values())
    for col in count_cols:
        out[col] = out[col].fillna(0).astype(int)
        ratio_col = col.replace("_count", "_ratio")
        out[ratio_col] = np.where(out["poi_total"] > 0, out[col] / out["poi_total"], 0.0)

    return out


def build_static_traffic_features(traffic_df: pd.DataFrame) -> pd.DataFrame:
    """将按天的 grid 级交通特征在时间维度上求均值，得到静态交通特征。"""
    feature_cols = [c for c in traffic_df.columns if c not in {"date", "grid_id", "grid_x", "grid_y"}]
    return traffic_df.groupby(["grid_x", "grid_y"], as_index=False)[feature_cols].mean()


def build_demand_features_from_anchor_ts(ts_df: pd.DataFrame) -> pd.DataFrame:
    """从锚点时间序列中汇总总量、均值、峰值及分场景需求统计特征。"""
    df = ts_df.copy()
    df["pickup_cnt"] = pd.to_numeric(df["pickup_cnt"], errors="coerce").fillna(0)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")

    all_stats = (
        df.groupby("anchor_id", as_index=False)["pickup_cnt"]
        .agg(["sum", "mean", "std", "max"])
        .reset_index()
        .rename(columns={"sum": "pickup_cnt_total", "mean": "pickup_cnt_mean", "std": "pickup_cnt_std", "max": "pickup_cnt_max"})
    )

    weekday = (
        df[df["daytype"].astype(str) == "工作日"]
        .groupby("anchor_id", as_index=False)["pickup_cnt"].mean()
        .rename(columns={"pickup_cnt": "pickup_cnt_weekday_mean"})
    )
    weekend = (
        df[df["daytype"].astype(str) == "周末"]
        .groupby("anchor_id", as_index=False)["pickup_cnt"].mean()
        .rename(columns={"pickup_cnt": "pickup_cnt_weekend_mean"})
    )
    morning = (
        df[df["hour"].between(7, 9, inclusive="both")]
        .groupby("anchor_id", as_index=False)["pickup_cnt"].mean()
        .rename(columns={"pickup_cnt": "pickup_cnt_morning_peak_mean"})
    )
    evening = (
        df[df["hour"].between(17, 19, inclusive="both")]
        .groupby("anchor_id", as_index=False)["pickup_cnt"].mean()
        .rename(columns={"pickup_cnt": "pickup_cnt_evening_peak_mean"})
    )

    out = all_stats
    for part in [weekday, weekend, morning, evening]:
        out = out.merge(part, on="anchor_id", how="left")
    return out


def build_demand_features_from_orders(order_df: pd.DataFrame) -> pd.DataFrame:
    """当缺少锚点时间序列时，从订单表中回退统计每个锚点的接单总量。"""
    return (
        order_df[order_df["pickup_anchor_id"].notna()]
        .groupby("pickup_anchor_id", as_index=False)
        .size()
        .rename(columns={"pickup_anchor_id": "anchor_id", "size": "pickup_cnt_total"})
    )


def main() -> None:
    """执行 anchor 特征构建主流程，并将结果保存为 `anchor_features.csv`。"""
    cfg = Config()
    root = project_root()

    anchors_path = root / cfg.anchors_csv
    poi_path = root / cfg.poi_csv
    grid_path = root / cfg.grid_csv
    traffic_path = root / cfg.traffic_daily_csv
    anchor_ts_path = root / cfg.anchor_ts_csv
    order_with_anchor_path = root / cfg.order_with_anchor_csv
    output_path = root / cfg.output_csv
    output_path.parent.mkdir(parents=True, exist_ok=True)

    missing_required = [p for p in [anchors_path, poi_path, grid_path, traffic_path] if not p.exists()]
    if missing_required:
        raise FileNotFoundError("缺少必需输入文件:\n" + "\n".join(str(p) for p in missing_required))

    print("=" * 72)
    print("构建 anchor 特征表")
    print("=" * 72)

    anchors = pd.read_csv(anchors_path)
    poi_df = pd.read_csv(poi_path)
    traffic_df = pd.read_csv(traffic_path)
    lon_breaks, lat_breaks, grid_n, grid_lookup = load_grid(grid_path)

    print(f"anchors 行数: {len(anchors)}")
    anchors = add_anchor_grid(anchors, lon_breaks, lat_breaks, grid_n, grid_lookup)

    poi_grid = build_poi_grid_features(poi_df)
    print(f"poi_grid_features 行数: {len(poi_grid)}")

    traffic_grid = build_static_traffic_features(traffic_df)
    print(f"grid 级低频交通特征行数: {len(traffic_grid)}")

    out = anchors.merge(poi_grid, left_on="anchor_grid_id", right_on="grid_id", how="left")
    out = out.drop(columns=["grid_id"], errors="ignore")
    out = out.merge(traffic_grid, left_on=["anchor_grid_x", "anchor_grid_y"], right_on=["grid_x", "grid_y"], how="left")
    out = out.drop(columns=["grid_x", "grid_y"], errors="ignore")

    traffic_cols_present = [c for c in TRAFFIC_FEATURE_COLUMNS if c in out.columns]
    if traffic_cols_present:
        out["has_taxi_traffic_feature"] = (~out[traffic_cols_present].isna().all(axis=1)).astype(int)
    else:
        out["has_taxi_traffic_feature"] = 0

    if anchor_ts_path.exists():
        anchor_ts = pd.read_csv(anchor_ts_path)
        demand_df = build_demand_features_from_anchor_ts(anchor_ts)
        print(f"使用 anchor_ts.csv 生成需求摘要特征: {len(demand_df)} 行")
    elif order_with_anchor_path.exists():
        order_with_anchor = pd.read_csv(order_with_anchor_path)
        demand_df = build_demand_features_from_orders(order_with_anchor)
        print(f"anchor_ts.csv 不存在，回退到 order_pickup_with_anchor.csv: {len(demand_df)} 行")
    else:
        demand_df = pd.DataFrame(columns=["anchor_id"])
        print("未找到 anchor_ts.csv / order_pickup_with_anchor.csv，跳过需求摘要特征")

    out = out.merge(demand_df, on="anchor_id", how="left")

    numeric_fill_zero = [c for c in out.columns if c.startswith("poi_") or c.startswith("pickup_cnt_")]
    for col in numeric_fill_zero:
        out[col] = out[col].fillna(0)

    if "has_taxi_traffic_feature" in out.columns:
        out["has_taxi_traffic_feature"] = out["has_taxi_traffic_feature"].fillna(0).astype(int)

    out.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"已输出: {output_path}")
    print(f"输出行数: {len(out)}")
    print("前 5 行预览:")
    print(out.head().to_string(index=False))
    print("完成。")


if __name__ == "__main__":
    main()
