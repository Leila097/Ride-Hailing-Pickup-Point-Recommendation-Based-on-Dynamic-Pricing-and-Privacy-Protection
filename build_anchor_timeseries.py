#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_anchor_timeseries.py

把订单聚合成“锚点-时间”需求序列，用作 TimesNet / 多任务训练集。

功能：
1. 读取 `processed_data/order_pickup_with_anchor.csv`
2. 过滤 `pickup_anchor_id` 为空的噪声订单
3. 自动识别上车时间列，并拆解时间字段：
   - t（30分钟时间戳）
   - date
   - hour
   - minute
   - min_half（0/1）
   - day_of_week（周一=1，周日=7）
   - daytype（工作日/周末）
4. 按 `(anchor_id, t)` 聚合 `pickup_cnt` 和等待时间标签
5. 生成“所有锚点 × 所有时间片”的完整网格，缺失补 0
6. 关联 `origin_data/Weather/weather.xlsx` 中的天气数据
7. 输出 `processed_data/anchor_ts.csv`

输出列为：
anchor_id, t, date, hour, minute, min_half, day_of_week, daytype, weather, pickup_cnt, avg_wait_time
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import argparse

import pandas as pd


@dataclass(frozen=True)
class Config:
    input_csv: Path = Path("processed_data") / "order_pickup_with_anchor.csv"
    output_csv: Path = Path("processed_data") / "anchor_ts.csv"
    weather_xlsx: Path = Path("origin_data") / "Weather" / "weather.xlsx"
    weather_csv_fallback: Path = Path("origin_data") / "Weather" / "weather.csv"
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    gps_csv: Path = Path("clean_data") / "GPSData_clean.csv"
    taxi_hourly_csv: Path = Path("processed_data") / "taxi_traffic_features_hourly.csv"
    pickup_time_col: Optional[str] = None
    wait_time_max_minutes: float = 180.0
    wait_time_clip_quantile: float = 0.995


def project_root() -> Path:
    return Path(__file__).resolve().parent


# 自动识别“需求发生时间”列
# 默认优先 pickup_time / accept_order_time / trip_start_time / arrive_origin_time
def detect_pickup_time_column(df: pd.DataFrame, cfg: Config) -> str:
    if cfg.pickup_time_col:
        if cfg.pickup_time_col not in df.columns:
            raise KeyError(f"指定的上车时间列不存在: {cfg.pickup_time_col}")
        return cfg.pickup_time_col

    candidates = [
        "pickup_time",
        "accept_order_time",
        "trip_start_time",
        "arrive_origin_time",
    ]
    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        "无法自动识别上车时间列，请手动指定。当前列为:\n"
        + ", ".join(df.columns.astype(str))
    )


# 根据订单时间构造时间特征
# 核心是把原始时间统一压到 30 分钟粒度：
# 例如 08:07 -> 08:00，08:35 -> 08:30
# 这样后面才能按统一时间片统计需求量

def build_time_features(df: pd.DataFrame, pickup_time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[pickup_time_col] = pd.to_datetime(out[pickup_time_col], errors="coerce")
    out = out[out[pickup_time_col].notna()].copy()
    if out.empty:
        raise RuntimeError("上车时间列转换后全部为空，无法构建时序数据。")

    # t：30分钟粒度时间戳，是后面聚合时最关键的字段
    out["t"] = out[pickup_time_col].dt.floor("30min")

    # 衍生出便于分析和建模的时间字段
    out["date"] = out["t"].dt.date.astype(str)
    out["month"] = out["t"].dt.month.astype(int)
    out["day"] = out["t"].dt.day.astype(int)
    out["hour"] = out["t"].dt.hour.astype(int)
    out["minute"] = out["t"].dt.minute.astype(int)

    # min_half：前半小时=0（:00），后半小时=1（:30）
    out["min_half"] = (out["minute"] >= 30).astype(int)

    # day_of_week：转成更直观的 1~7（周一=1，周日=7）
    out["day_of_week"] = (out["t"].dt.dayofweek + 1).astype(int)

    # daytype：这里只做最基础的工作日/周末划分
    out["daytype"] = out["day_of_week"].isin([6, 7]).map({True: "周末", False: "工作日"})
    return out


def aggregate_pickup_counts(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["pickup_anchor_id", "t"], as_index=False)
        .size()
        .rename(columns={"pickup_anchor_id": "anchor_id", "size": "pickup_cnt"})
    )
    return grouped


def detect_wait_time_column(df: pd.DataFrame) -> Optional[str]:
    """自动识别可用于 ETA/等待时间标签的列。

    当前优先使用更接近“接单后赶来接客耗时”的 `searching_minutes`；
    如果没有，再回退到 `pick_up_minutes`。
    """
    candidates = [
        "searching_minutes",
        "pick_up_minutes",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def aggregate_wait_time(df: pd.DataFrame, wait_time_col: Optional[str], cfg: Config) -> pd.DataFrame:
    """按 `(anchor_id, t)` 聚合平均等待时间标签。

    对于没有可用等待时长列的场景，返回空表，后续会统一补零，
    这样可以让下游先把双任务数据链路跑通。
    """
    if wait_time_col is None:
        return pd.DataFrame(columns=["anchor_id", "t", "avg_wait_time"])

    out = df.copy()
    out[wait_time_col] = pd.to_numeric(out[wait_time_col], errors="coerce")
    out = out[out[wait_time_col].notna()].copy()
    out = out[out[wait_time_col] >= 0].copy()
    if out.empty:
        return pd.DataFrame(columns=["anchor_id", "t", "avg_wait_time"])

    out = out[out[wait_time_col] <= cfg.wait_time_max_minutes].copy()
    if out.empty:
        return pd.DataFrame(columns=["anchor_id", "t", "avg_wait_time"])

    clip_upper = out[wait_time_col].quantile(cfg.wait_time_clip_quantile)
    if pd.notna(clip_upper):
        clip_upper = min(float(clip_upper), float(cfg.wait_time_max_minutes))
        out[wait_time_col] = out[wait_time_col].clip(upper=clip_upper)

    grouped = (
        out.groupby(["pickup_anchor_id", "t"], as_index=False)[wait_time_col]
        .mean()
        .rename(columns={"pickup_anchor_id": "anchor_id", wait_time_col: "avg_wait_time"})
    )
    return grouped


def load_weather_table(weather_xlsx_path: Path, weather_csv_path: Path) -> pd.DataFrame:
    if weather_xlsx_path.exists():
        weather_df = pd.read_excel(weather_xlsx_path)
        weather_source = weather_xlsx_path
    elif weather_csv_path.exists():
        weather_df = pd.read_csv(weather_csv_path)
        weather_source = weather_csv_path
    else:
        raise FileNotFoundError(
            f"找不到天气文件: {weather_xlsx_path} 或 {weather_csv_path}"
        )

    required_cols = {"month", "day", "weather"}
    missing_cols = required_cols.difference(weather_df.columns)
    if missing_cols:
        raise KeyError(
            f"天气文件缺少必要列: {sorted(missing_cols)}，来源文件: {weather_source}"
        )

    weather_df = weather_df[["month", "day", "weather"]].copy()
    weather_df["month"] = pd.to_numeric(weather_df["month"], errors="coerce")
    weather_df["day"] = pd.to_numeric(weather_df["day"], errors="coerce")
    weather_df = weather_df.dropna(subset=["month", "day", "weather"]).copy()
    weather_df["month"] = weather_df["month"].astype(int)
    weather_df["day"] = weather_df["day"].astype(int)
    weather_df = weather_df.drop_duplicates(subset=["month", "day"], keep="first")

    if weather_df.empty:
        raise RuntimeError(f"天气文件为空或清洗后无有效记录: {weather_source}")

    return weather_df


def _load_anchor_grid_table(anchors_path: Path) -> pd.DataFrame:
    """读取 anchor 所在网格，用于把 GPS/taxi 供给特征映射到 anchor。"""
    if not anchors_path.exists():
        raise FileNotFoundError(f"找不到 anchors.csv，无法合并供给特征: {anchors_path}")

    anchors = pd.read_csv(anchors_path)
    required = {"anchor_id", "center_grid_x", "center_grid_y"}
    missing = required.difference(anchors.columns)
    if missing:
        raise KeyError(f"anchors.csv 缺少网格列，无法合并供给特征: {sorted(missing)}")

    out = anchors[["anchor_id", "center_grid_x", "center_grid_y"]].copy()
    out["anchor_id"] = out["anchor_id"].astype(str)
    out["center_grid_x"] = pd.to_numeric(out["center_grid_x"], errors="coerce")
    out["center_grid_y"] = pd.to_numeric(out["center_grid_y"], errors="coerce")
    out = out.dropna(subset=["center_grid_x", "center_grid_y"]).drop_duplicates("anchor_id")
    out["center_grid_x"] = out["center_grid_x"].astype(int)
    out["center_grid_y"] = out["center_grid_y"].astype(int)
    return out


def build_gps_supply_features(gps_path: Path) -> pd.DataFrame:
    """把 GPS 轨迹分块聚合为半小时网格级车辆供给特征。"""
    output_columns = ["date", "hour", "min_half", "center_grid_x", "center_grid_y", "gps_supply_cnt", "gps_avg_speed"]
    if not gps_path.exists():
        return pd.DataFrame(columns=output_columns)

    usecols = ["car_id", "speed", "date", "hour", "min_half", "grid_x", "grid_y"]
    available_columns = pd.read_csv(gps_path, nrows=0).columns.tolist()
    required = set(usecols).difference(available_columns)
    if required:
        return pd.DataFrame(columns=output_columns)

    chunk_size = 1_000_000
    speed_parts: list[pd.DataFrame] = []
    supply_key_parts: list[pd.DataFrame] = []

    for chunk in pd.read_csv(gps_path, usecols=usecols, chunksize=chunk_size):
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce").dt.date.astype(str)
        for column in ["hour", "min_half", "grid_x", "grid_y"]:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk["speed"] = pd.to_numeric(chunk["speed"], errors="coerce")
        chunk = chunk.dropna(subset=["date", "hour", "min_half", "grid_x", "grid_y"])
        if chunk.empty:
            continue

        chunk["hour"] = chunk["hour"].astype("int16")
        chunk["min_half"] = chunk["min_half"].astype("int8")
        chunk["grid_x"] = chunk["grid_x"].astype("int16")
        chunk["grid_y"] = chunk["grid_y"].astype("int16")

        speed_chunk = (
            chunk.groupby(["date", "hour", "min_half", "grid_x", "grid_y"], as_index=False)
            .agg(speed_sum=("speed", "sum"), speed_count=("speed", "count"))
        )
        speed_parts.append(speed_chunk)

        supply_keys = chunk[["date", "hour", "min_half", "grid_x", "grid_y", "car_id"]].dropna(subset=["car_id"])
        if not supply_keys.empty:
            supply_key_parts.append(supply_keys.drop_duplicates())

    if not speed_parts and not supply_key_parts:
        return pd.DataFrame(columns=output_columns)

    group_keys = ["date", "hour", "min_half", "grid_x", "grid_y"]
    if speed_parts:
        speed_all = pd.concat(speed_parts, ignore_index=True)
        speed_grouped = speed_all.groupby(group_keys, as_index=False).agg(
            speed_sum=("speed_sum", "sum"),
            speed_count=("speed_count", "sum"),
        )
        speed_grouped["gps_avg_speed"] = speed_grouped["speed_sum"] / speed_grouped["speed_count"].clip(lower=1)
        speed_grouped = speed_grouped[group_keys + ["gps_avg_speed"]]
    else:
        speed_grouped = pd.DataFrame(columns=group_keys + ["gps_avg_speed"])

    if supply_key_parts:
        supply_all = pd.concat(supply_key_parts, ignore_index=True).drop_duplicates()
        supply_grouped = supply_all.groupby(group_keys, as_index=False).size().rename(columns={"size": "gps_supply_cnt"})
    else:
        supply_grouped = pd.DataFrame(columns=group_keys + ["gps_supply_cnt"])

    grouped = supply_grouped.merge(speed_grouped, on=group_keys, how="outer")
    grouped["gps_supply_cnt"] = pd.to_numeric(grouped["gps_supply_cnt"], errors="coerce").fillna(0.0)
    grouped["gps_avg_speed"] = pd.to_numeric(grouped["gps_avg_speed"], errors="coerce").fillna(0.0)
    grouped = grouped.rename(columns={"grid_x": "center_grid_x", "grid_y": "center_grid_y"})
    grouped["hour"] = grouped["hour"].astype(int)
    grouped["min_half"] = grouped["min_half"].astype(int)
    grouped["center_grid_x"] = grouped["center_grid_x"].astype(int)
    grouped["center_grid_y"] = grouped["center_grid_y"].astype(int)
    return grouped[output_columns]


def build_taxi_supply_features(taxi_hourly_path: Path) -> pd.DataFrame:
    """读取 taxi hourly 表，提取可作为供给/速度的网格级特征。"""
    if not taxi_hourly_path.exists():
        return pd.DataFrame(columns=["date", "hour", "center_grid_x", "center_grid_y"])

    taxi = pd.read_csv(taxi_hourly_path)
    required = {"date", "hour", "grid_x", "grid_y"}
    if required.difference(taxi.columns):
        return pd.DataFrame(columns=["date", "hour", "center_grid_x", "center_grid_y"])

    taxi = taxi.rename(columns={"grid_x": "center_grid_x", "grid_y": "center_grid_y"}).copy()
    taxi["date"] = pd.to_datetime(taxi["date"], errors="coerce").dt.date.astype(str)
    for column in ["hour", "center_grid_x", "center_grid_y"]:
        taxi[column] = pd.to_numeric(taxi[column], errors="coerce")
    taxi = taxi.dropna(subset=["date", "hour", "center_grid_x", "center_grid_y"])
    taxi["hour"] = taxi["hour"].astype(int)
    taxi["center_grid_x"] = taxi["center_grid_x"].astype(int)
    taxi["center_grid_y"] = taxi["center_grid_y"].astype(int)

    keep_cols = [
        c for c in [
            "date",
            "hour",
            "center_grid_x",
            "center_grid_y",
            "avg_speed_full_car_hourly",
            "car_visit_count_hourly",
            "dropoff_count_hourly",
            "pickup_count_hourly",
            "var_speed_full_car_hourly",
        ]
        if c in taxi.columns
    ]
    return taxi[keep_cols]


def attach_supply_features(
    ts_df: pd.DataFrame,
    anchor_grid_df: pd.DataFrame,
    gps_supply_df: pd.DataFrame,
    taxi_supply_df: pd.DataFrame,
) -> pd.DataFrame:
    """把 anchor-time 面板与 GPS/taxi 供给特征合并。"""
    out = ts_df.merge(anchor_grid_df, on="anchor_id", how="left")
    if out[["center_grid_x", "center_grid_y"]].isna().any().any():
        missing = out.loc[out[["center_grid_x", "center_grid_y"]].isna().any(axis=1), "anchor_id"].drop_duplicates().tolist()
        raise ValueError(f"以下 anchor_id 缺少网格坐标，无法合并供给特征: {missing[:10]}")

    out = out.merge(
        gps_supply_df,
        on=["date", "hour", "min_half", "center_grid_x", "center_grid_y"],
        how="left",
    )
    out = out.merge(
        taxi_supply_df,
        on=["date", "hour", "center_grid_x", "center_grid_y"],
        how="left",
    )

    numeric_defaults = {
        "gps_supply_cnt": 0.0,
        "gps_avg_speed": 0.0,
        "avg_speed_full_car_hourly": 0.0,
        "car_visit_count_hourly": 0.0,
        "dropoff_count_hourly": 0.0,
        "pickup_count_hourly": 0.0,
        "var_speed_full_car_hourly": 0.0,
    }
    for column, default in numeric_defaults.items():
        if column not in out.columns:
            out[column] = default
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(default).astype(float)

    out["supply_cnt"] = out["gps_supply_cnt"].where(out["gps_supply_cnt"] > 0, out["car_visit_count_hourly"])
    out["supply_cnt"] = pd.to_numeric(out["supply_cnt"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["speed_feature"] = out["gps_avg_speed"].where(out["gps_avg_speed"] > 0, out["avg_speed_full_car_hourly"])
    out["speed_feature"] = pd.to_numeric(out["speed_feature"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return out



# 补全完整的“锚点 × 时间片”面板数据
# 没有订单的时间片，必须写成 pickup_cnt = 0，不能直接缺失
def build_full_timeseries(
    anchors: pd.Index,
    time_index: pd.DatetimeIndex,
    agg_df: pd.DataFrame,
    wait_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    anchor_grid_df: pd.DataFrame,
    gps_supply_df: pd.DataFrame,
    taxi_supply_df: pd.DataFrame,
) -> pd.DataFrame:
    full_index = pd.MultiIndex.from_product(
        [anchors.tolist(), time_index],
        names=["anchor_id", "t"],
    )
    full_df = full_index.to_frame(index=False)

    # 左连接真实聚合结果；没匹配上的组合说明该时间片订单数为 0
    merged = full_df.merge(agg_df, on=["anchor_id", "t"], how="left")
    merged["pickup_cnt"] = merged["pickup_cnt"].fillna(0).astype(int)
    merged = merged.merge(wait_df, on=["anchor_id", "t"], how="left")
    # 没有订单或没有可用时长记录的时间片统一补 0，方便第一版双任务训练。
    merged["avg_wait_time"] = pd.to_numeric(merged["avg_wait_time"], errors="coerce").fillna(0.0).astype(float)

    merged["date"] = merged["t"].dt.date.astype(str)
    merged["month"] = merged["t"].dt.month.astype(int)
    merged["day"] = merged["t"].dt.day.astype(int)
    merged["hour"] = merged["t"].dt.hour.astype(int)
    merged["minute"] = merged["t"].dt.minute.astype(int)
    merged["min_half"] = (merged["minute"] >= 30).astype(int)
    merged["day_of_week"] = (merged["t"].dt.dayofweek + 1).astype(int)
    merged["daytype"] = merged["day_of_week"].isin([6, 7]).map({True: "周末", False: "工作日"})

    merged = merged.merge(weather_df, on=["month", "day"], how="left")
    merged["weather"] = merged["weather"].fillna("unknown").astype(str)
    merged = attach_supply_features(merged, anchor_grid_df, gps_supply_df, taxi_supply_df)

    merged = merged[
        [
            "anchor_id",
            "t",
            "date",
            "hour",
            "minute",
            "min_half",
            "day_of_week",
            "daytype",
            "weather",
            "pickup_cnt",
            "avg_wait_time",
            "supply_cnt",
            "gps_supply_cnt",
            "gps_avg_speed",
            "speed_feature",
            "car_visit_count_hourly",
            "pickup_count_hourly",
            "dropoff_count_hourly",
            "avg_speed_full_car_hourly",
            "var_speed_full_car_hourly",
        ]
    ].sort_values(["anchor_id", "t"]).reset_index(drop=True)

    merged["t"] = merged["t"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return merged


# 允许命令行手动传入时间列名
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建锚点-时间需求序列（TimesNet 训练集）")
    parser.add_argument(
        "--pickup-time-col",
        type=str,
        default=None,
        help="手动指定上车时间列，如 accept_order_time",
    )
    return parser.parse_args()


# 主流程：
# 1) 读文件
# 2) 过滤掉 DBSCAN 里的噪声点订单
# 3) 拆时间字段
# 4) 按锚点+时间聚合 pickup_cnt / avg_wait_time
# 5) 补齐完整时间网格
# 6) 关联天气
# 7) 输出 anchor_ts.csv
def main() -> None:
    args = parse_args()
    cfg = Config(pickup_time_col=args.pickup_time_col)

    root = project_root()
    input_path = root / cfg.input_csv
    output_path = root / cfg.output_csv
    weather_xlsx_path = root / cfg.weather_xlsx
    weather_csv_path = root / cfg.weather_csv_fallback
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件: {input_path}")

    print("=" * 72)
    print("构建锚点-时间需求序列")
    print(f"输入文件: {input_path}")
    print("=" * 72)

    df = pd.read_csv(input_path)
    if "pickup_anchor_id" not in df.columns:
        raise KeyError("输入文件缺少 pickup_anchor_id 列。")

    before_rows = len(df)
    df = df[df["pickup_anchor_id"].notna()].copy()
    print(f"过滤噪声订单后: {before_rows} -> {len(df)}")
    if df.empty:
        raise RuntimeError("过滤噪声订单后无数据，无法构建时序。")

    pickup_time_col = detect_pickup_time_column(df, cfg)
    print(f"识别到上车时间列: {pickup_time_col}")

    df = build_time_features(df, pickup_time_col)
    print(f"可用时间记录数: {len(df)}")

    wait_time_col = detect_wait_time_column(df)
    print(f"识别到等待时间列: {wait_time_col or '未找到，后续将补 0'}")

    weather_df = load_weather_table(weather_xlsx_path, weather_csv_path)
    anchor_grid_df = _load_anchor_grid_table(root / cfg.anchors_csv)
    gps_supply_df = build_gps_supply_features(root / cfg.gps_csv)
    taxi_supply_df = build_taxi_supply_features(root / cfg.taxi_hourly_csv)
    print(f"天气记录数: {len(weather_df)}")
    print(f"GPS 半小时供给特征行数: {len(gps_supply_df)}")
    print(f"Taxi 小时供给特征行数: {len(taxi_supply_df)}")

    # 先得到真实出现过订单的 anchor-time 组合
    agg_df = aggregate_pickup_counts(df)
    wait_df = aggregate_wait_time(df, wait_time_col, cfg)
    print(f"实际出现的 (anchor_id, t) 组合数: {len(agg_df)}")
    print(f"带等待时间标签的 (anchor_id, t) 组合数: {len(wait_df)}")

    # 有效锚点集合
    anchors = pd.Index(sorted(df["pickup_anchor_id"].astype(str).unique().tolist()), name="anchor_id")

    # 从最早到最晚订单时间，按 30 分钟生成完整时间轴
    time_start = df["t"].min()
    time_end = df["t"].max()
    full_time_index = pd.date_range(start=time_start, end=time_end, freq="30min")

    print(f"锚点数: {len(anchors)}")
    print(f"时间范围: {time_start} -> {time_end}")
    print(f"时间片数: {len(full_time_index)}")

    result = build_full_timeseries(
        anchors,
        full_time_index,
        agg_df,
        wait_df,
        weather_df,
        anchor_grid_df,
        gps_supply_df,
        taxi_supply_df,
    )
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"已输出: {output_path}")
    print(f"输出行数: {len(result)}")
    print("完成。")


if __name__ == "__main__":
    main()
