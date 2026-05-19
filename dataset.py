from __future__ import annotations

"""dataset.py

把 `anchor_ts.csv` 和 `anchor_features.csv` 整理成训练可直接使用的张量与数据集。

这个模块主要负责 4 件事：
1. 检查时序表和静态特征表是否存在、字段是否完整；
2. 确认 `anchor_id` 能否在时序数据和静态数据之间完全对齐；
3. 把原始 DataFrame 转成模型输入需要的张量；
4. 按滑动窗口方式生成 train / val / test 数据集。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# 时序表中最少要有的字段。
REQUIRED_TS_COLUMNS = {
    "anchor_id",
    "t",
    "hour",
    "day_of_week",
    "pickup_cnt",
}

# 默认动态特征：主要来自 anchor_ts.csv，会按时间变化。
DEFAULT_DYNAMIC_COLUMNS = [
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
    "hour",
    "min_half",
    "day_of_week",
    "weather_code",
]

# 默认静态特征：主要来自 anchor_features.csv 或 anchors.csv，不随时间变化。
DEFAULT_STATIC_COLUMNS = [
    "anchor_lon",
    "anchor_lat",
    "anchor_grid_x",
    "anchor_grid_y",
    "poi_total",
    "poi_commercial_count",
    "poi_residential_count",
    "poi_transport_count",
    "poi_other_count",
    "has_taxi_traffic_feature",
    "pickup_cnt_total",
    "pickup_cnt_mean",
    "pickup_cnt_std",
    "pickup_cnt_max",
]

DEFAULT_TARGET_COLUMNS = {
    "demand": "pickup_cnt",
    "eta": "avg_wait_time",
    "supply": "supply_cnt",
}


@dataclass
class DataConfig:
    """数据准备阶段的配置。

    这个配置类统一管理：
    - 数据文件路径；
    - 滑动窗口长度；
    - 预测步长；
    - 数据集划分比例；
    - 默认特征列；
    - 是否对目标值做 `log1p`。
    """

    project_root: Path
    ts_csv: Path = Path("processed_data") / "anchor_ts.csv"
    feature_csv: Path = Path("processed_data") / "anchor_features.csv"
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    lookback: int = 48
    horizon: int = 1
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    dynamic_columns: Optional[List[str]] = None
    static_columns: Optional[List[str]] = None
    target_columns: Optional[Dict[str, str]] = None
    use_log1p_target: bool = False
    fillna_value: float = 0.0
    use_cache: bool = False
    rebuild_cache: bool = False
    cache_dir: Path = Path("processed_data") / "cache"
    max_anchors: int = 0
    max_timestamps: int = 0

    @property
    def ts_path(self) -> Path:
        """返回时序表的绝对路径。"""
        return self.project_root / self.ts_csv

    @property
    def feature_path(self) -> Path:
        """返回锚点静态特征表的绝对路径。"""
        return self.project_root / self.feature_csv

    @property
    def anchors_path(self) -> Path:
        """返回基础锚点坐标表的绝对路径。"""
        return self.project_root / self.anchors_csv

    @property
    def cache_path(self) -> Path:
        """返回当前数据配置对应的缓存文件路径。"""
        cache_root = self.project_root / self.cache_dir
        payload = {
            "ts_csv": str(self.ts_csv),
            "feature_csv": str(self.feature_csv),
            "anchors_csv": str(self.anchors_csv),
            "dynamic_columns": self.dynamic_columns or DEFAULT_DYNAMIC_COLUMNS,
            "static_columns": self.static_columns,
            "target_columns": self.target_columns or DEFAULT_TARGET_COLUMNS,
            "use_log1p_target": self.use_log1p_target,
            "fillna_value": self.fillna_value,
            "max_anchors": self.max_anchors,
            "max_timestamps": self.max_timestamps,
        }
        digest = hashlib.md5(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
        return cache_root / f"prepared_data_{digest}.pt"


@dataclass
class PreparedData:
    """保存数据预处理后的结果。

    训练脚本拿到这个对象后，就不需要再关心 CSV 细节了，
    直接使用其中的张量和元信息即可。
    """

    anchor_ids: List[str]
    timestamps: List[str]
    dynamic_tensor: torch.Tensor
    static_tensor: torch.Tensor
    target_tensor: torch.Tensor
    target_tensors: Dict[str, torch.Tensor]
    dynamic_columns: List[str]
    static_columns: List[str]
    target_columns: Dict[str, str]
    weather_mapping: Dict[str, int]
    diagnostics: Dict[str, object]


class AnchorWindowDataset(Dataset):
    """把整段时间序列切成监督学习样本。

    一个样本由三部分组成：
    - `x_dyn`: 过去 `lookback` 个时间步的动态特征；
    - `x_static`: 所有锚点的静态特征；
    - `y`: 未来 `horizon` 个时间步的预测目标。

    返回的数据形状大致是：
    - `x_dyn`: [lookback, N, C_dyn]
    - `x_static`: [N, C_static]
    - `y`: [horizon, N]
    """

    def __init__(
        self,
        dynamic_tensor: torch.Tensor,
        static_tensor: torch.Tensor,
        target_tensor: torch.Tensor,
        target_tensors: Dict[str, torch.Tensor],
        sample_indices: Sequence[int],
        lookback: int,
        horizon: int,
    ) -> None:
        self.dynamic_tensor = dynamic_tensor
        self.static_tensor = static_tensor
        self.target_tensor = target_tensor
        self.target_tensors = target_tensors
        self.sample_indices = list(sample_indices)
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self) -> int:
        """返回当前数据集可用样本数。"""
        return len(self.sample_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """根据样本起点切出一个滑动窗口样本。"""
        start = self.sample_indices[idx]
        end = start + self.lookback
        target_end = end + self.horizon
        targets = {
            name: tensor[end:target_end]
            for name, tensor in self.target_tensors.items()
        }
        return {
            "x_dyn": self.dynamic_tensor[start:end],
            "x_static": self.static_tensor,
            "y": self.target_tensor[end:target_end],
            "targets": targets,
        }


def _ensure_file(path: Path, description: str) -> None:
    """检查文件是否存在，不存在时抛出带说明的错误。"""
    if not path.exists():
        raise FileNotFoundError(f"缺少{description}: {path}")



def _to_float32_array(series: pd.Series, fillna_value: float) -> np.ndarray:
    """Convert a Series to a single float32 array."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    if np.isnan(values).any():
        np.nan_to_num(values, copy=False, nan=np.float32(fillna_value))
    return values


def _resolve_ts_read_columns(
    available_columns: Sequence[str],
    dynamic_columns: Sequence[str],
    target_columns: Dict[str, str],
) -> List[str]:
    """Read only the columns needed during training."""
    available = set(available_columns)
    selected = set(REQUIRED_TS_COLUMNS)
    selected.update(dynamic_columns)
    selected.update(target_columns.values())

    if "weather_code" in selected and "weather_code" not in available and "weather" in available:
        selected.add("weather")

    return [col for col in available_columns if col in selected]


def _prepare_weather_code(ts_df: pd.DataFrame) -> Dict[str, int]:
    """Populate weather_code in place and return the mapping."""
    if "weather" in ts_df.columns:
        weather_series = ts_df["weather"].fillna("unknown").astype(str)
        categories = sorted(weather_series.unique().tolist())
        mapping = {name: idx for idx, name in enumerate(categories)}
        ts_df["weather_code"] = weather_series.map(mapping).astype(np.int16)
        return mapping

    if "weather_code" in ts_df.columns:
        weather_values = pd.to_numeric(ts_df["weather_code"], errors="coerce").fillna(0).astype(np.int16)
        ts_df["weather_code"] = weather_values
        unique_codes = sorted(pd.unique(weather_values).tolist())
        return {str(code): int(code) for code in unique_codes}

    ts_df["weather_code"] = np.zeros(len(ts_df), dtype=np.int16)
    return {"unknown": 0}


def _encode_weather(ts_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """把天气文本列编码成整数类别。

    目的：
    - 训练时不能直接把中文天气字符串喂给模型；
    - 需要把它变成数值特征 `weather_code`；
    - 同时保留编码映射，方便后续推理或复现。
    """
    return ts_df, _prepare_weather_code(ts_df)



def _load_static_features(cfg: DataConfig) -> pd.DataFrame:
    """加载静态特征表。

    优先使用 `anchor_features.csv`，因为它包含更丰富的 POI、交通和需求摘要特征；
    如果它还没生成，则回退到 `anchors.csv`，至少保证图构建和最小模型训练可以继续。
    """
    if cfg.feature_path.exists():
        static_df = pd.read_csv(cfg.feature_path)
    else:
        _ensure_file(cfg.anchors_path, "anchors.csv")
        static_df = pd.read_csv(cfg.anchors_path)

    if "anchor_id" not in static_df.columns:
        raise KeyError("静态特征文件缺少 anchor_id 列。")

    static_df["anchor_id"] = static_df["anchor_id"].astype(str)
    if static_df["anchor_id"].duplicated().any():
        dup_count = int(static_df["anchor_id"].duplicated().sum())
        raise ValueError(f"静态特征中的 anchor_id 不唯一，重复数: {dup_count}")
    return static_df


def _limit_panel_data(
    ts_df: pd.DataFrame,
    static_df: pd.DataFrame,
    max_anchors: int,
    max_timestamps: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """按 anchor 和时间片截取小面板，用于快速调试和生成小缓存。"""
    if max_anchors > 0:
        keep_anchor_ids = sorted(ts_df["anchor_id"].unique().tolist())[:max_anchors]
        ts_df = ts_df[ts_df["anchor_id"].isin(keep_anchor_ids)].copy()
        static_df = static_df[static_df["anchor_id"].isin(keep_anchor_ids)].copy()

    if max_timestamps > 0:
        keep_times = sorted(ts_df["t"].drop_duplicates().tolist())[:max_timestamps]
        ts_df = ts_df[ts_df["t"].isin(keep_times)].copy()

    return ts_df, static_df



def _check_full_panel(ts_df: pd.DataFrame, anchor_ids: List[str]) -> Dict[str, object]:
    """检查时序表是否是完整的“时间 × 锚点”面板。

    这一步非常关键，因为后面要把表 reshape 成 `[T, N, C]`：
    - 如果某些时间片缺锚点，会 reshape 失败或顺序错乱；
    - 如果同一个 `(anchor_id, t)` 重复出现，也会导致样本不可靠。
    """
    num_times = int(ts_df["t"].nunique())
    expected_rows = len(anchor_ids) * num_times
    actual_rows = len(ts_df)
    is_full_panel = expected_rows == actual_rows

    diagnostics = {
        "num_anchors": len(anchor_ids),
        "num_timestamps": num_times,
        "expected_rows": expected_rows,
        "actual_rows": actual_rows,
        "is_full_panel": is_full_panel,
        "duplicate_anchor_t": bool(ts_df.duplicated(subset=["anchor_id", "t"]).any()),
    }
    if diagnostics["duplicate_anchor_t"]:
        raise ValueError("anchor_ts.csv 中存在重复的 (anchor_id, t) 记录。")
    if not is_full_panel:
        raise ValueError(
            "anchor_ts.csv 不是完整时间面板。"
            f" 期望行数={expected_rows}, 实际行数={actual_rows}。"
        )
    return diagnostics



def _legacy_load_and_prepare_data_old(cfg: DataConfig) -> PreparedData:
    """加载并整理训练所需的全部数据。

    这是本模块最核心的函数，负责完成整条数据准备链：
    1. 读取时序表；
    2. 校验必要字段；
    3. 编码天气；
    4. 读取静态特征；
    5. 检查 `anchor_id` 是否完全对齐；
    6. 检查时序是否是完整面板；
    7. 提取动态特征、静态特征和目标值；
    8. 转成 PyTorch 张量并返回。
    """
    _ensure_file(cfg.ts_path, "anchor_ts.csv")
    ts_df = pd.read_csv(cfg.ts_path)

    missing_ts = REQUIRED_TS_COLUMNS.difference(ts_df.columns)
    if missing_ts:
        raise KeyError(f"anchor_ts.csv 缺少必要列: {sorted(missing_ts)}")

    ts_df = ts_df.copy()
    ts_df["anchor_id"] = ts_df["anchor_id"].astype(str)
    ts_df["t"] = pd.to_datetime(ts_df["t"], errors="coerce")
    if ts_df["t"].isna().any():
        raise ValueError("anchor_ts.csv 中存在无法解析的时间列 t。")

    ts_df, weather_mapping = _encode_weather(ts_df)
    static_df = _load_static_features(cfg)
    ts_df, static_df = _limit_panel_data(ts_df, static_df, cfg.max_anchors, cfg.max_timestamps)

    ts_anchor_ids = sorted(ts_df["anchor_id"].unique().tolist())
    static_anchor_ids = sorted(static_df["anchor_id"].unique().tolist())
    if ts_anchor_ids != static_anchor_ids:
        ts_only = sorted(set(ts_anchor_ids) - set(static_anchor_ids))
        static_only = sorted(set(static_anchor_ids) - set(ts_anchor_ids))
        raise ValueError(
            "anchor_ts 与静态特征文件中的 anchor_id 集合不一致。"
            f"\n仅在 anchor_ts 中出现: {ts_only[:10]}"
            f"\n仅在静态文件中出现: {static_only[:10]}"
        )

    diagnostics = _check_full_panel(ts_df, ts_anchor_ids)

    anchor_ids = ts_anchor_ids
    timestamps = sorted(ts_df["t"].dt.strftime("%Y-%m-%d %H:%M:%S").unique().tolist())

    # 这里统一排序，确保后续 reshape 时，时间维和锚点维的顺序稳定一致。
    ts_df["t_str"] = ts_df["t"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ts_df = ts_df.sort_values(["t", "anchor_id"]).reset_index(drop=True)
    static_df = static_df.sort_values("anchor_id").reset_index(drop=True)

    dynamic_columns = cfg.dynamic_columns or DEFAULT_DYNAMIC_COLUMNS
    for col in dynamic_columns:
        if col not in ts_df.columns:
            ts_df[col] = cfg.fillna_value

    static_columns = cfg.static_columns or [c for c in DEFAULT_STATIC_COLUMNS if c in static_df.columns]
    if not static_columns:
        fallback_cols = [c for c in static_df.columns if c != "anchor_id"]
        if not fallback_cols:
            raise ValueError("静态特征文件中没有可用于建模的数值列。")
        static_columns = fallback_cols

    dynamic_frame = ts_df[dynamic_columns].copy()
    for col in dynamic_columns:
        dynamic_frame[col] = pd.to_numeric(dynamic_frame[col], errors="coerce").fillna(cfg.fillna_value)

    target_columns = dict(DEFAULT_TARGET_COLUMNS) if cfg.target_columns is None else dict(cfg.target_columns)
    if not target_columns:
        raise ValueError("target_columns 不能为空，至少需要一个预测任务。")

    target_arrays: Dict[str, np.ndarray] = {}
    for target_name, source_col in target_columns.items():
        if source_col not in ts_df.columns:
            raise KeyError(
                f"目标任务 {target_name!r} 依赖的列 {source_col!r} 不在 anchor_ts.csv 中。"
            )
        target_series = pd.to_numeric(ts_df[source_col], errors="coerce").fillna(cfg.fillna_value)
        target_values = target_series.to_numpy(dtype=np.float32)
        if target_name == "demand" and cfg.use_log1p_target:
            target_values = np.log1p(target_values)
        target_arrays[target_name] = target_values

    static_frame = static_df[["anchor_id"] + static_columns].copy()
    for col in static_columns:
        static_frame[col] = pd.to_numeric(static_frame[col], errors="coerce").fillna(cfg.fillna_value)

    num_times = len(timestamps)
    num_anchors = len(anchor_ids)
    num_dyn = len(dynamic_columns)

    dynamic_array = dynamic_frame.to_numpy(dtype=np.float32).reshape(num_times, num_anchors, num_dyn)
    reshaped_target_arrays = {
        name: values.reshape(num_times, num_anchors)
        for name, values in target_arrays.items()
    }
    target_array = reshaped_target_arrays["demand"]
    static_array = static_frame[static_columns].to_numpy(dtype=np.float32)

    diagnostics.update(
        {
            "weather_mapping": weather_mapping,
            "dynamic_columns": dynamic_columns,
            "static_columns": static_columns,
            "target_columns": target_columns,
            "use_log1p_target": cfg.use_log1p_target,
        }
    )

    prepared = PreparedData(
        anchor_ids=anchor_ids,
        timestamps=timestamps,
        dynamic_tensor=torch.from_numpy(dynamic_array),
        static_tensor=torch.from_numpy(static_array),
        target_tensor=torch.from_numpy(target_array),
        target_tensors={name: torch.from_numpy(arr) for name, arr in reshaped_target_arrays.items()},
        dynamic_columns=dynamic_columns,
        static_columns=static_columns,
        target_columns=target_columns,
        weather_mapping=weather_mapping,
        diagnostics=diagnostics,
    )



    return prepared


def load_and_prepare_data(cfg: DataConfig) -> PreparedData:
    """Load CSV data and convert it into model-ready tensors."""
    if cfg.use_cache and cfg.cache_path.exists() and not cfg.rebuild_cache:
        print("加载数据缓存: " + str(cfg.cache_path))
        return torch.load(cfg.cache_path, map_location="cpu", weights_only=False)

    dynamic_columns = list(cfg.dynamic_columns or DEFAULT_DYNAMIC_COLUMNS)
    target_columns = dict(DEFAULT_TARGET_COLUMNS) if cfg.target_columns is None else dict(cfg.target_columns)
    if not target_columns:
        raise ValueError("target_columns cannot be empty.")

    _ensure_file(cfg.ts_path, "anchor_ts.csv")
    available_ts_columns = pd.read_csv(cfg.ts_path, nrows=0).columns.tolist()

    missing_ts = REQUIRED_TS_COLUMNS.difference(available_ts_columns)
    if missing_ts:
        raise KeyError(f"anchor_ts.csv missing required columns: {sorted(missing_ts)}")

    ts_read_columns = _resolve_ts_read_columns(available_ts_columns, dynamic_columns, target_columns)
    ts_df = pd.read_csv(
        cfg.ts_path,
        usecols=ts_read_columns,
        parse_dates=["t"],
    )

    ts_df["anchor_id"] = ts_df["anchor_id"].astype(str)
    if ts_df["t"].isna().any():
        raise ValueError("anchor_ts.csv contains invalid timestamps in column 't'.")

    ts_df, weather_mapping = _encode_weather(ts_df)
    static_df = _load_static_features(cfg)
    ts_df, static_df = _limit_panel_data(ts_df, static_df, cfg.max_anchors, cfg.max_timestamps)

    ts_anchor_ids = sorted(ts_df["anchor_id"].unique().tolist())
    static_anchor_ids = sorted(static_df["anchor_id"].unique().tolist())
    if ts_anchor_ids != static_anchor_ids:
        ts_only = sorted(set(ts_anchor_ids) - set(static_anchor_ids))
        static_only = sorted(set(static_anchor_ids) - set(ts_anchor_ids))
        raise ValueError(
            "anchor_id sets differ between anchor_ts and static feature files."
            f"\nOnly in anchor_ts: {ts_only[:10]}"
            f"\nOnly in static features: {static_only[:10]}"
        )

    diagnostics = _check_full_panel(ts_df, ts_anchor_ids)

    anchor_ids = ts_anchor_ids
    ts_df.sort_values(["t", "anchor_id"], kind="stable", inplace=True, ignore_index=True)
    static_df.sort_values("anchor_id", kind="stable", inplace=True, ignore_index=True)
    timestamps = ts_df["t"].drop_duplicates().dt.strftime("%Y-%m-%d %H:%M:%S").tolist()

    static_columns = cfg.static_columns or [c for c in DEFAULT_STATIC_COLUMNS if c in static_df.columns]
    if not static_columns:
        fallback_cols = [c for c in static_df.columns if c != "anchor_id"]
        if not fallback_cols:
            raise ValueError("No usable numeric static feature columns were found.")
        static_columns = fallback_cols

    num_rows = len(ts_df)
    num_times = len(timestamps)
    num_anchors = len(anchor_ids)
    num_dyn = len(dynamic_columns)

    dynamic_array_2d = np.empty((num_rows, num_dyn), dtype=np.float32)
    for idx, col in enumerate(dynamic_columns):
        if col in ts_df.columns:
            dynamic_array_2d[:, idx] = _to_float32_array(ts_df[col], cfg.fillna_value)
        else:
            dynamic_array_2d[:, idx] = np.float32(cfg.fillna_value)

    target_arrays: Dict[str, np.ndarray] = {}
    for target_name, source_col in target_columns.items():
        if source_col not in ts_df.columns:
            raise KeyError(f"Target task {target_name!r} depends on missing column {source_col!r}.")
        target_values = _to_float32_array(ts_df[source_col], cfg.fillna_value)
        if target_name == "demand" and cfg.use_log1p_target:
            target_values = np.log1p(target_values)
        target_arrays[target_name] = target_values

    static_array = np.empty((len(static_df), len(static_columns)), dtype=np.float32)
    for idx, col in enumerate(static_columns):
        static_array[:, idx] = _to_float32_array(static_df[col], cfg.fillna_value)

    dynamic_array = dynamic_array_2d.reshape(num_times, num_anchors, num_dyn)
    reshaped_target_arrays = {
        name: values.reshape(num_times, num_anchors)
        for name, values in target_arrays.items()
    }
    target_array = reshaped_target_arrays["demand"]

    diagnostics.update(
        {
            "weather_mapping": weather_mapping,
            "dynamic_columns": dynamic_columns,
            "static_columns": static_columns,
            "target_columns": target_columns,
            "use_log1p_target": cfg.use_log1p_target,
        }
    )

    prepared = PreparedData(
        anchor_ids=anchor_ids,
        timestamps=timestamps,
        dynamic_tensor=torch.from_numpy(dynamic_array),
        static_tensor=torch.from_numpy(static_array),
        target_tensor=torch.from_numpy(target_array),
        target_tensors={name: torch.from_numpy(arr) for name, arr in reshaped_target_arrays.items()},
        dynamic_columns=dynamic_columns,
        static_columns=static_columns,
        target_columns=target_columns,
        weather_mapping=weather_mapping,
        diagnostics=diagnostics,
    )


    if cfg.use_cache:
        cfg.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(prepared, cfg.cache_path)
        print("已保存数据缓存: " + str(cfg.cache_path))
    return prepared


def build_window_splits(cfg: DataConfig, prepared: PreparedData) -> Dict[str, AnchorWindowDataset]:
    """根据滑动窗口起点，把样本切成 train / val / test。

    注意这里不是按“行”切，而是按“样本起始时间”切。
    这样可以保证：
    - 每个样本都有完整的历史窗口和预测窗口；
    - 训练、验证、测试之间保持时间顺序。
    """
    total_time = prepared.dynamic_tensor.shape[0]
    max_start = total_time - cfg.lookback - cfg.horizon + 1
    if max_start <= 0:
        raise ValueError(
            f"时间长度不足，无法构造样本: total_time={total_time}, lookback={cfg.lookback}, horizon={cfg.horizon}"
        )

    all_indices = np.arange(max_start)
    train_end = int(max_start * cfg.train_ratio)
    val_end = int(max_start * (cfg.train_ratio + cfg.val_ratio))

    train_indices = all_indices[:train_end]
    val_indices = all_indices[train_end:val_end]
    test_indices = all_indices[val_end:]

    if len(train_indices) == 0 or len(test_indices) == 0:
        raise ValueError("train/test 划分后为空，请调整 lookback、horizon 或划分比例。")

    return {
        "train": AnchorWindowDataset(prepared.dynamic_tensor, prepared.static_tensor, prepared.target_tensor, prepared.target_tensors, train_indices, cfg.lookback, cfg.horizon),
        "val": AnchorWindowDataset(prepared.dynamic_tensor, prepared.static_tensor, prepared.target_tensor, prepared.target_tensors, val_indices, cfg.lookback, cfg.horizon),
        "test": AnchorWindowDataset(prepared.dynamic_tensor, prepared.static_tensor, prepared.target_tensor, prepared.target_tensors, test_indices, cfg.lookback, cfg.horizon),
    }



def summarize_prepared_data(prepared: PreparedData) -> Dict[str, object]:
    """把预处理结果整理成一个便于打印的摘要字典。

    这个函数主要给训练脚本用，用来快速确认：
    - 样本的时间长度和锚点数；
    - 动态/静态特征张量形状；
    - 天气类别数量；
    - 数据校验阶段得到的诊断信息。
    """
    return {
        "num_anchors": len(prepared.anchor_ids),
        "num_timestamps": len(prepared.timestamps),
        "dynamic_shape": tuple(prepared.dynamic_tensor.shape),
        "static_shape": tuple(prepared.static_tensor.shape),
        "target_shape": tuple(prepared.target_tensor.shape),
        "target_shapes": {name: tuple(tensor.shape) for name, tensor in prepared.target_tensors.items()},
        "dynamic_columns": prepared.dynamic_columns,
        "static_columns": prepared.static_columns,
        "target_columns": prepared.target_columns,
        "weather_mapping_size": len(prepared.weather_mapping),
        **prepared.diagnostics,
    }
