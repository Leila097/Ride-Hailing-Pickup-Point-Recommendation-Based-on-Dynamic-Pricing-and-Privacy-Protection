from __future__ import annotations

"""recommendation_system.py

基于当前项目训练产物的最小可用上车点推荐模块。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import argparse

import numpy as np
import pandas as pd
import torch

from dataset import DataConfig, load_and_prepare_data
from graph_builder import GraphConfig, build_anchor_similarity_edge_index
from model import ModelConfig, TimesGATv2ForecastModel


@dataclass
class PricingConfig:
    """计价与供需调价相关配置。

    用于估算从推荐上车点到目的地的价格：
    - ``base_fare``、``per_km_rate``、``per_min_rate`` 控制基础费用。
    - ``surge_alpha`` 根据需求/供给不平衡程度调整动态倍率。
    - ``surge_min`` 和 ``surge_max`` 限制动态倍率的上下界。
    - fallback 参数用于模型没有预测等待时间或速度时兜底。
    """

    base_fare: float = 10.0
    per_km_rate: float = 2.5
    per_min_rate: float = 0.5
    surge_alpha: float = 0.35
    surge_min: float = 0.85
    surge_max: float = 2.20
    fallback_speed_kmh: float = 25.0
    fallback_wait_min: float = 5.0


@dataclass
class RankingConfig:
    """推荐排序相关配置。

    最终分数由需求、距离、等待时间和预估价格四部分加权得到：
    - 需求越高越推荐。
    - 距离越近、等待越短、价格越低越推荐。
    - ``top_k`` 控制返回多少个上车点。
    - 推荐机制开始时先触发隐私保护：以乘客精准 GPS 为中心做动态模糊圆筛选，
      直到圆内至少包含 ``privacy_k`` 个 anchor，或达到 ``max_walk_radius_m``。
    """

    demand_weight: float = 0.50
    supply_balance_weight: float = 0.10
    distance_weight: float = 0.20
    wait_weight: float = 0.10
    price_weight: float = 0.10
    top_k: int = 5
    initial_privacy_radius_m: float = 50.0
    min_privacy_radius_m: float = 150.0
    privacy_radius_step_m: float = 50.0
    max_walk_radius_m: float = 300.0
    privacy_k: int = 3
    candidate_radius_m: Optional[float] = None


@dataclass
class RecommendationConfig:
    """推荐系统的总配置。

    ``project_root`` 指向项目根目录，其余路径默认都是相对项目根目录的文件位置：
    - ``anchors_csv``：基础 anchor 坐标表。
    - ``feature_csv``：带统计特征的 anchor 表，存在时优先使用。
    - ``model_ckpt``：训练好的 TimesGATv2 模型权重。

    ``ranking`` 和 ``pricing`` 分别控制推荐打分与价格估算逻辑。
    """

    project_root: Path
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    feature_csv: Path = Path("processed_data") / "anchor_features.csv"
    model_ckpt: Path = Path("best_times_gatv2_model.pt")
    ranking: RankingConfig = field(default_factory=RankingConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)

    @property
    def anchors_path(self) -> Path:
        """返回基础 anchor 坐标表的绝对路径。"""

        return self.project_root / self.anchors_csv

    @property
    def feature_path(self) -> Path:
        """返回 anchor 特征表的绝对路径。"""

        return self.project_root / self.feature_csv

    @property
    def model_path(self) -> Path:
        """返回训练模型 checkpoint 的绝对路径。"""

        return self.project_root / self.model_ckpt


class AnchorDemandRecommender:
    """基于需求预测、距离、等待时间和价格的上车点推荐器。

    推荐流程大致为：
    1. 读取 anchor 坐标与统计特征。
    2. 使用训练好的模型预测最新一帧各 anchor 的未来需求；若模型不存在，则用历史均值兜底。
    3. 根据用户当前位置筛选附近候选 anchor。
    4. 估算步行时间、行程距离、行程时间和价格。
    5. 对候选点打分排序，返回 Top-K 推荐结果。
    """

    def __init__(self, cfg: RecommendationConfig) -> None:
        """初始化推荐器并加载 anchor 表。

        这里不会立刻加载深度学习模型，模型预测只在 ``predict_latest_demand`` 被调用时执行，
        这样可以避免只使用外部传入预测结果时产生不必要的模型加载开销。
        """

        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.anchor_df = self._load_anchor_table()

    def _load_anchor_table(self) -> pd.DataFrame:
        """读取并清洗 anchor 表。

        优先读取 ``anchor_features.csv``，因为它通常包含 ``pickup_cnt_mean``、``point_count`` 等统计特征；
        如果该文件不存在，则退回到基础 ``anchors.csv``。函数会检查必要列、转换经纬度类型、去除无效坐标，
        并为后续推荐需要的统计列补默认值。
        """

        source = self.cfg.feature_path if self.cfg.feature_path.exists() else self.cfg.anchors_path
        if not source.exists():
            raise FileNotFoundError(f"找不到锚点文件: {source}")

        df = pd.read_csv(source)
        required = ["anchor_id", "anchor_lon", "anchor_lat"]
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise KeyError(f"锚点文件缺少必要列: {missing}")

        out = df.copy()
        out["anchor_id"] = out["anchor_id"].astype(str)
        out["anchor_lon"] = pd.to_numeric(out["anchor_lon"], errors="coerce")
        out["anchor_lat"] = pd.to_numeric(out["anchor_lat"], errors="coerce")
        out = out.dropna(subset=["anchor_lon", "anchor_lat"]).drop_duplicates("anchor_id").reset_index(drop=True)

        for column, default_value in {"pickup_cnt_mean": 0.0, "point_count": 1.0}.items():
            if column not in out.columns:
                out[column] = default_value
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(default_value)
        return out

    @staticmethod
    def _haversine_m(lon1: np.ndarray, lat1: np.ndarray, lon2: float, lat2: float) -> np.ndarray:
        """使用 Haversine 公式计算球面距离，单位为米。

        ``lon1`` 和 ``lat1`` 可以是一组 anchor 坐标数组，``lon2`` 和 ``lat2`` 是单个目标点坐标。
        返回值与输入数组长度一致，常用于计算用户当前位置到所有 anchor 的距离，
        或推荐上车点到目的地的行程距离。
        """

        lon1r, lat1r, lon2r, lat2r = map(np.deg2rad, [lon1, lat1, lon2, lat2])
        dlon = lon1r - lon2r
        dlat = lat1r - lat2r
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
        return 6_371_000.0 * 2.0 * np.arcsin(np.sqrt(a))

    @staticmethod
    def _scale(series: pd.Series, reverse: bool = False) -> pd.Series:
        """把一列数值归一化到 0 到 1，供加权打分使用。

        ``reverse=False`` 表示数值越大得分越高，适合需求量等正向指标；
        ``reverse=True`` 表示数值越小得分越高，适合距离、等待时间、价格等成本指标。
        如果整列数值都相同，则统一给 0.5，避免除以 0。
        """

        vals = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
        mn, mx = float(vals.min()), float(vals.max())
        if np.isclose(mn, mx):
            scaled = pd.Series(np.full(len(vals), 0.5), index=vals.index, dtype=float)
        else:
            scaled = (vals - mn) / (mx - mn)
        return 1.0 - scaled if reverse else scaled

    def _build_proxy_prediction_df(self) -> pd.DataFrame:
        """构造一个不依赖模型的兜底预测表。

        当模型 checkpoint 不存在时，推荐系统仍然可以工作：
        - 用历史平均上车量 ``pickup_cnt_mean`` 作为需求预测。
        - 用 anchor 覆盖点数量的平方根近似供给能力。
        - 等待时间和速度使用配置中的 fallback 默认值。
        """

        out = self.anchor_df[["anchor_id", "pickup_cnt_mean", "point_count"]].copy()
        out["demand_pred"] = out["pickup_cnt_mean"].clip(lower=0.0)
        out["supply_pred"] = np.maximum(1.0, np.sqrt(out["point_count"]))
        out["eta_pred"] = self.cfg.pricing.fallback_wait_min
        out["speed_pred"] = self.cfg.pricing.fallback_speed_kmh
        return out[["anchor_id", "demand_pred", "supply_pred", "eta_pred", "speed_pred"]]

    def predict_latest_state(self) -> pd.DataFrame:
        """预测最近一个时间窗口之后的各 anchor 需求、供给和等待状态。

        如果存在训练好的模型，会复用 checkpoint 中保存的数据配置、图配置和模型配置，
        重新准备最新数据窗口并输出每个 anchor 的 ``demand_pred``。如果模型同时预测 ``eta``，
        则使用模型输出作为等待时间；否则根据需求/供给不平衡程度估计等待时间。

        返回表包含推荐阶段需要的字段：``anchor_id``、``demand_pred``、``supply_pred``、
        ``eta_pred`` 和 ``speed_pred``。如果没有模型文件，则返回历史统计兜底预测。
        """

        if not self.cfg.model_path.exists():
            return self._build_proxy_prediction_df()

        checkpoint = torch.load(self.cfg.model_path, map_location=self.device)
        data_meta = checkpoint.get("data_config", {})
        model_meta = checkpoint.get("model_config", {})
        graph_meta = checkpoint.get("graph_config", {})
        target_columns = checkpoint.get("target_columns")
        output_tasks = tuple(checkpoint.get("output_tasks", [])) or tuple((target_columns or {}).keys()) or ("demand",)

        data_cfg = DataConfig(
            project_root=self.cfg.project_root,
            lookback=int(data_meta.get("lookback", 48)),
            horizon=int(data_meta.get("horizon", 1)),
            use_log1p_target=bool(data_meta.get("use_log1p_target", False)),
            target_columns=target_columns,
        )
        prepared = load_and_prepare_data(data_cfg)

        edge_index, graph_anchor_ids = build_anchor_similarity_edge_index(
            GraphConfig(
                project_root=self.cfg.project_root,
                top_similar=int(graph_meta.get("top_similar", graph_meta.get("k_neighbors", 8))),
            ),
            prepared.anchor_ids,
        )
        if graph_anchor_ids != prepared.anchor_ids:
            raise ValueError("图中的 anchor 顺序与数据中的 anchor 顺序不一致。")

        model_cfg = ModelConfig(
            dynamic_input_dim=int(model_meta.get("dynamic_input_dim", prepared.dynamic_tensor.shape[-1])),
            static_input_dim=int(model_meta.get("static_input_dim", prepared.static_tensor.shape[-1])),
            hidden_dim=int(model_meta.get("hidden_dim", 64)),
            timesnet_dim=int(model_meta.get("timesnet_dim", 64)),
            num_periods=int(model_meta.get("num_periods", 3)),
            gat_heads=int(model_meta.get("gat_heads", 2)),
            dropout=float(model_meta.get("dropout", 0.1)),
            horizon=int(model_meta.get("horizon", data_cfg.horizon)),
            output_tasks=output_tasks,
        )

        model = TimesGATv2ForecastModel(model_cfg).to(self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        x_dyn = prepared.dynamic_tensor[-data_cfg.lookback :].unsqueeze(0).to(self.device)
        x_static = prepared.static_tensor.to(self.device)
        edge_index = edge_index.to(self.device)

        with torch.no_grad():
            pred_dict = model(x_dyn, x_static, edge_index)

        demand_pred = pred_dict["demand"][0].detach().cpu().numpy()
        if data_cfg.use_log1p_target:
            demand_pred = np.expm1(demand_pred)
        demand_pred = np.maximum(demand_pred, 0.0)

        out = pd.DataFrame({"anchor_id": prepared.anchor_ids, "demand_pred": demand_pred[0].astype(float)})
        out = out.merge(self.anchor_df[["anchor_id", "pickup_cnt_mean", "point_count"]], on="anchor_id", how="left")
        if "supply" in pred_dict:
            supply_pred = pred_dict["supply"][0, 0].detach().cpu().numpy()
            out["supply_pred"] = np.maximum(1.0, supply_pred.astype(float))
        else:
            out["supply_pred"] = np.maximum(1.0, np.sqrt(out["point_count"].fillna(1.0)))
        if "eta" in pred_dict:
            eta_pred = pred_dict["eta"][0, 0].detach().cpu().numpy()
            out["eta_pred"] = np.maximum(0.0, eta_pred.astype(float))
        else:
            imbalance = out["demand_pred"] / out["supply_pred"].clip(lower=1.0)
            out["eta_pred"] = np.maximum(1.0, self.cfg.pricing.fallback_wait_min / np.sqrt(np.maximum(imbalance, 1e-6)))
        out["speed_pred"] = self.cfg.pricing.fallback_speed_kmh
        return out[["anchor_id", "demand_pred", "supply_pred", "eta_pred", "speed_pred"]]

    def predict_latest_demand(self) -> pd.DataFrame:
        """兼容旧接口，实际返回需求、供给、等待和速度预测。"""
        return self.predict_latest_state()

    def _select_privacy_candidates(self, merged: pd.DataFrame) -> Tuple[pd.DataFrame, float, int, bool]:
        """按 k-匿名隐私保护半径筛选候选 anchor。

        推荐机制开始时以乘客精准 GPS 为中心，先用 ``initial_privacy_radius_m`` 检查圆内 anchor 数量。
        若初始圆内数量达到 ``privacy_k``，则使用 ``min_privacy_radius_m`` 作为模糊圆；若只有 1 到 k-1 个，
        则扩大一个步长；若没有 anchor，则扩大两个步长。之后如果仍不足 ``privacy_k``，继续按步长扩大，
        直到达到 ``max_walk_radius_m``。如果达到步行上限后仍不足 k 个，则返回步行上限内可用 anchor。
        """

        ranking_cfg = self.cfg.ranking
        target_k = max(1, int(ranking_cfg.privacy_k))
        step_m = max(float(ranking_cfg.privacy_radius_step_m), 1.0)
        initial_radius_m = max(float(ranking_cfg.initial_privacy_radius_m), 0.0)
        min_radius_m = max(float(ranking_cfg.min_privacy_radius_m), initial_radius_m)
        max_radius_m = max(float(ranking_cfg.max_walk_radius_m), min_radius_m)

        initial_count = int((merged["distance_m"] <= initial_radius_m).sum())
        if initial_count >= target_k:
            radius_m = min_radius_m
        elif initial_count > 0:
            radius_m = min(min_radius_m + step_m, max_radius_m)
        else:
            radius_m = min(min_radius_m + 2.0 * step_m, max_radius_m)

        candidate_df = merged[merged["distance_m"] <= radius_m].copy()
        while len(candidate_df) < target_k and radius_m < max_radius_m:
            radius_m = min(radius_m + step_m, max_radius_m)
            candidate_df = merged[merged["distance_m"] <= radius_m].copy()

        return candidate_df, radius_m, len(candidate_df), len(candidate_df) >= target_k

    def _estimate_trip_metrics(
        self,
        candidate_df: pd.DataFrame,
        destination: Optional[Tuple[float, float]],
    ) -> pd.DataFrame:
        """为候选上车点估算步行、行程和价格相关指标。

        ``candidate_df`` 需要已经包含候选 anchor 到用户当前位置的 ``distance_m``，函数会进一步计算：
        - ``walk_time_min``：按 5 km/h 步行速度估算到上车点的时间。
        - ``trip_distance_m`` 和 ``trip_time_min``：如果提供目的地，则估算从上车点到目的地的行程。
        - ``surge_multiplier``：根据需求/供给比例得到的动态调价倍率。
        - ``estimated_price``：基础费用乘以动态调价倍率后的预估价格。
        """

        out = candidate_df.copy()
        out["walk_time_min"] = out["distance_m"] / 1000.0 / 5.0 * 60.0

        if destination is None:
            out["trip_distance_m"] = 0.0
            out["trip_time_min"] = 0.0
        else:
            dest_lon, dest_lat = destination
            trip_distance = self._haversine_m(
                out["anchor_lon"].to_numpy(dtype=float),
                out["anchor_lat"].to_numpy(dtype=float),
                dest_lon,
                dest_lat,
            )
            out["trip_distance_m"] = trip_distance
            out["trip_time_min"] = trip_distance / 1000.0 / out["speed_pred"].clip(lower=1.0) * 60.0

        imbalance = out["demand_pred"] / out["supply_pred"].clip(lower=1.0)
        surge = (1.0 + self.cfg.pricing.surge_alpha * (imbalance - 1.0)).clip(
            self.cfg.pricing.surge_min,
            self.cfg.pricing.surge_max,
        )
        trip_km = out["trip_distance_m"] / 1000.0
        base_price = (
            self.cfg.pricing.base_fare
            + self.cfg.pricing.per_km_rate * trip_km
            + self.cfg.pricing.per_min_rate * out["trip_time_min"]
        )
        out["surge_multiplier"] = surge
        out["estimated_price"] = base_price * surge
        return out

    def _score_candidates(self, candidate_df: pd.DataFrame, has_destination: bool = False) -> pd.DataFrame:
        """对候选上车点进行综合打分并排序。

        打分前会分别把需求、距离、等待时间和价格缩放到 0 到 1：
        - 需求是正向指标，越大越好。
        - 距离、等待时间和价格是反向指标，越小越好。

        当用户提供目的地时，价格估算包含候选上车点到目的地的行程距离和时间，
        因此适当提高价格权重；未提供目的地时使用默认权重。
        最终按综合分从高到低排序；如果分数相同，则优先选择预测需求更高的 anchor。
        """

        out = candidate_df.copy()
        if has_destination:
            demand_weight = 0.50
            supply_balance_weight = 0.10
            distance_weight = 0.20
            wait_weight = 0.10
            price_weight = 0.10
        else:
            demand_weight = self.cfg.ranking.demand_weight
            supply_balance_weight = self.cfg.ranking.supply_balance_weight
            distance_weight = self.cfg.ranking.distance_weight
            wait_weight = self.cfg.ranking.wait_weight
            price_weight = self.cfg.ranking.price_weight

        out["supply_demand_ratio"] = out["supply_pred"].clip(lower=1.0) / out["demand_pred"].clip(lower=1.0)
        out["score"] = (
            demand_weight * self._scale(out["demand_pred"])
            + supply_balance_weight * self._scale(out["supply_demand_ratio"])
            + distance_weight * self._scale(out["distance_m"], reverse=True)
            + wait_weight * self._scale(out["eta_pred"], reverse=True)
            + price_weight * self._scale(out["estimated_price"], reverse=True)
        )
        out = out.sort_values(["score", "demand_pred"], ascending=[False, False]).reset_index(drop=True)
        out["rank"] = np.arange(1, len(out) + 1)
        return out

    def recommend(
        self,
        pickup_location: Tuple[float, float],
        destination_location: Optional[Tuple[float, float]] = None,
        prediction_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """根据当前位置返回 Top-K 推荐上车点。

        参数说明：
        - ``pickup_location``：用户当前经纬度，格式为 ``(lon, lat)``。
        - ``destination_location``：可选目的地经纬度；提供后会估算行程距离、时间和价格。
        - ``prediction_df``：可选外部预测结果；不传时会调用 ``predict_latest_demand`` 自动预测。

        推荐逻辑：先把 anchor 表与预测表合并，再计算当前位置到每个 anchor 的距离。
        随后在推荐机制最开始触发隐私保护：以乘客精准 GPS 为中心，从基础模糊半径开始检索，
        如果圆内 anchor 数量不足 ``privacy_k``，就按步长动态扩大半径，直到满足 k-匿名或达到步行上限。
        最后估算行程指标、综合打分并返回排名前 ``top_k`` 的结果。若步行上限内完全没有 anchor，
        则进入 fallback 模式，返回最近 anchor 作为参考，并标记其超出步行范围的距离。
        """

        pred_df = self.predict_latest_state() if prediction_df is None else prediction_df.copy()
        pred_df["anchor_id"] = pred_df["anchor_id"].astype(str)

        merged = self.anchor_df.merge(pred_df, on="anchor_id", how="left")
        merged["demand_pred"] = pd.to_numeric(merged["demand_pred"], errors="coerce").fillna(
            merged["pickup_cnt_mean"].clip(lower=0.0)
        )
        merged["supply_pred"] = pd.to_numeric(merged["supply_pred"], errors="coerce").fillna(
            np.maximum(1.0, np.sqrt(merged["point_count"]))
        )
        merged["eta_pred"] = pd.to_numeric(merged["eta_pred"], errors="coerce").fillna(
            self.cfg.pricing.fallback_wait_min
        )
        merged["speed_pred"] = pd.to_numeric(merged["speed_pred"], errors="coerce").fillna(
            self.cfg.pricing.fallback_speed_kmh
        )

        pickup_lon, pickup_lat = pickup_location
        merged["distance_m"] = self._haversine_m(
            merged["anchor_lon"].to_numpy(dtype=float),
            merged["anchor_lat"].to_numpy(dtype=float),
            pickup_lon,
            pickup_lat,
        )

        candidate_df, privacy_radius_m, privacy_anchor_count, privacy_k_satisfied = self._select_privacy_candidates(merged)
        max_walk_radius_m = float(self.cfg.ranking.max_walk_radius_m)
        is_fallback = False
        fallback_reason = ""
        if candidate_df.empty:
            candidate_df = merged.nsmallest(self.cfg.ranking.top_k * 3, "distance_m").copy()
            privacy_radius_m = max_walk_radius_m
            privacy_anchor_count = 0
            privacy_k_satisfied = False
            is_fallback = True
            fallback_reason = "no_anchor_within_walk_radius"

        candidate_df["privacy_radius_m"] = privacy_radius_m
        candidate_df["privacy_anchor_count"] = privacy_anchor_count
        candidate_df["privacy_k"] = max(1, int(self.cfg.ranking.privacy_k))
        candidate_df["privacy_k_satisfied"] = privacy_k_satisfied
        candidate_df["within_walk_limit"] = candidate_df["distance_m"] <= max_walk_radius_m
        candidate_df["excess_walk_distance_m"] = (candidate_df["distance_m"] - max_walk_radius_m).clip(lower=0.0)
        candidate_df["is_fallback"] = is_fallback
        candidate_df["fallback_reason"] = fallback_reason

        candidate_df = self._estimate_trip_metrics(candidate_df, destination_location)
        ranked = self._score_candidates(candidate_df, has_destination=destination_location is not None)
        keep_cols = [
            "rank",
            "anchor_id",
            "anchor_lon",
            "anchor_lat",
            "score",
            "demand_pred",
            "supply_pred",
            "eta_pred",
            "distance_m",
            "walk_time_min",
            "privacy_radius_m",
            "privacy_anchor_count",
            "privacy_k",
            "privacy_k_satisfied",
            "within_walk_limit",
            "excess_walk_distance_m",
            "is_fallback",
            "fallback_reason",
            "trip_distance_m",
            "trip_time_min",
            "surge_multiplier",
            "estimated_price",
        ]
        return ranked[keep_cols].head(self.cfg.ranking.top_k).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    必须提供用户当前位置 ``pickup-lon`` 和 ``pickup-lat``；目的地经纬度是可选的。
    如果提供目的地，输出结果中会包含更真实的行程距离、行程时间和预估价格。
    """

    parser = argparse.ArgumentParser(description="Generate pickup-anchor recommendations from the trained model")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument(
        "--model-ckpt",
        type=str,
        default="best_times_gatv2_model.pt",
        help="模型 checkpoint 路径；相对路径会基于 project-root 解析。",
    )
    parser.add_argument("--pickup-lon", type=float, required=True)
    parser.add_argument("--pickup-lat", type=float, required=True)
    parser.add_argument("--dest-lon", type=float, default=None)
    parser.add_argument("--dest-lat", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--privacy-k", type=int, default=3)
    parser.add_argument("--initial-privacy-radius-m", type=float, default=50.0)
    parser.add_argument("--min-privacy-radius-m", type=float, default=150.0)
    parser.add_argument("--privacy-radius-step-m", type=float, default=50.0)
    parser.add_argument("--max-walk-radius-m", type=float, default=300.0)
    parser.add_argument("--candidate-radius-m", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(Path("processed_data") / "recommendation_results.csv"),
        help="推荐结果保存路径，默认保存到 processed_data/recommendation_results.csv",
    )
    return parser.parse_args()


def main() -> None:
    """命令行入口：生成最新需求预测并打印上车点推荐结果。"""

    args = parse_args()
    cfg = RecommendationConfig(project_root=Path(args.project_root), model_ckpt=Path(args.model_ckpt))
    cfg.ranking.top_k = args.top_k
    cfg.ranking.privacy_k = args.privacy_k
    cfg.ranking.initial_privacy_radius_m = args.initial_privacy_radius_m
    cfg.ranking.min_privacy_radius_m = args.min_privacy_radius_m
    cfg.ranking.privacy_radius_step_m = args.privacy_radius_step_m
    cfg.ranking.max_walk_radius_m = args.max_walk_radius_m
    cfg.ranking.candidate_radius_m = args.candidate_radius_m

    recommender = AnchorDemandRecommender(cfg)
    pickup = (args.pickup_lon, args.pickup_lat)
    destination = None if args.dest_lon is None or args.dest_lat is None else (args.dest_lon, args.dest_lat)

    pred_df = recommender.predict_latest_state()
    result = recommender.recommend(pickup_location=pickup, destination_location=destination, prediction_df=pred_df)

    output_path = Path(args.output_csv)
    if not output_path.is_absolute():
        output_path = cfg.project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print("最新一步需求预测摘要")
    print(pred_df.sort_values("demand_pred", ascending=False).head(10).to_string(index=False))
    print("=" * 80)
    print("上车点推荐结果")
    if result.empty:
        print("无可用推荐结果。")
    else:
        print(result.to_string(index=False))
    print(f"已保存推荐结果: {output_path} (rows={len(result)})")


if __name__ == "__main__":
    main()
