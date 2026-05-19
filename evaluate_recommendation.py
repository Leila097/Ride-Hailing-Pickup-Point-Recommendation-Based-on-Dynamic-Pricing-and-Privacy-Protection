from __future__ import annotations

"""evaluate_recommendation.py

评估上车点推荐效果，支持全局 Top-K 和给定当前位置的本地推荐。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import argparse

import numpy as np
import pandas as pd
import torch

from dataset import DataConfig, build_window_splits, load_and_prepare_data
from graph_builder import GraphConfig, build_anchor_similarity_edge_index
from model import ModelConfig, TimesGATv2ForecastModel
from recommendation_system import AnchorDemandRecommender, RecommendationConfig


@dataclass
class EvalResult:
    """单个推荐策略在测试集上的聚合评估结果。

    字段名中的 ``@k`` 均表示只考察推荐列表前 ``k`` 个上车点：
    - hit_rate_at_k：至少命中一个真实 Top-K 热门上车点的样本占比。
    - precision_at_k：推荐 Top-K 中有多少比例属于真实 Top-K。
    - recall_at_k：真实 Top-K 中有多少比例被推荐列表覆盖。
    - ndcg_at_k：考虑排序位置和真实需求强度的归一化排序质量。
    - lift_vs_global_mean：推荐点真实需求均值相对全体点平均需求的提升倍数。
    """

    name: str
    hit_rate_at_k: float
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    avg_true_demand_in_rec: float
    avg_true_demand_oracle_topk: float
    avg_all_anchor_demand: float
    lift_vs_global_mean: float
    lift_vs_local_candidate_mean: float
    avg_distance_m: float
    avg_eta_pred: float
    avg_estimated_price: float
    privacy_k_satisfied_rate: float
    within_walk_limit_rate: float
    sample_count: int


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    支持两种评估方式：
    1. 不传入当前位置时，直接在全局所有 anchor 中按预测需求取 Top-K。
    2. 传入 ``pickup-lon`` 和 ``pickup-lat`` 时，只在当前位置附近候选 anchor 中做本地推荐。
    """

    parser = argparse.ArgumentParser(description="Evaluate Top-K pickup-anchor recommendation")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument(
        "--model-ckpt",
        type=str,
        default="best_times_gatv2_model.pt",
        help="模型 checkpoint 路径；相对路径会基于 project-root 解析。",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--pickup-lon", type=float, default=None)
    parser.add_argument("--pickup-lat", type=float, default=None)
    parser.add_argument("--candidate-radius-m", type=float, default=3000.0)
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    parser.add_argument("--output-name", type=str, default="recommendation_eval")
    parser.add_argument("--max-anchors", type=int, default=0, help="只评估前 N 个 anchor；0 表示使用全部 anchor。")
    parser.add_argument("--max-timestamps", type=int, default=0, help="只评估前 N 个时间片；0 表示使用全部时间片。")
    parser.add_argument("--use-cache", action="store_true", help="启用预处理数据缓存，避免重复读取大 CSV。")
    parser.add_argument("--rebuild-cache", action="store_true", help="忽略已有缓存，重新生成评估用缓存。")
    return parser.parse_args()


def _load_checkpoint(project_root: Path, model_ckpt: str | Path) -> dict:
    """读取指定的模型 checkpoint。

    checkpoint 中不仅包含模型权重，还包含当时的数据配置、图配置、模型配置和预测任务列表。
    评估时复用这些元信息，能保证模型结构和数据预处理方式与训练阶段一致。
    """

    ckpt_path = Path(model_ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = project_root / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到模型权重: {ckpt_path}")
    return torch.load(ckpt_path, map_location="cpu")


def _build_context(
    args: argparse.Namespace,
) -> Tuple[dict, DataConfig, object, torch.Tensor, TimesGATv2ForecastModel, torch.device]:
    """构建一次评估所需的完整运行上下文。

    主要步骤包括：
    1. 加载 checkpoint，并从中恢复训练时的数据、图和模型超参数。
    2. 重新读取并整理时序数据，得到动态特征、静态特征、目标张量和 anchor 顺序。
    3. 按训练阶段的图配置重建锚点画像相似性图边。
    4. 初始化 ``TimesGATv2ForecastModel``，加载权重并切换到 eval 模式。

    返回值中的 ``prepared`` 是数据准备结果，包含后续滑窗评估需要的所有张量。
    """

    project_root = Path(args.project_root)
    checkpoint = _load_checkpoint(project_root, args.model_ckpt)
    data_meta = checkpoint.get("data_config", {})
    model_meta = checkpoint.get("model_config", {})
    graph_meta = checkpoint.get("graph_config", {})
    target_columns = checkpoint.get("target_columns")
    output_tasks = tuple(checkpoint.get("output_tasks", [])) or tuple((target_columns or {}).keys()) or ("demand",)

    data_cfg = DataConfig(
        project_root=project_root,
        lookback=int(data_meta.get("lookback", 48)),
        horizon=int(data_meta.get("horizon", 1)),
        use_log1p_target=bool(data_meta.get("use_log1p_target", False)),
        target_columns=target_columns,
        use_cache=bool(args.use_cache),
        rebuild_cache=bool(args.rebuild_cache),
        max_anchors=int(args.max_anchors),
        max_timestamps=int(args.max_timestamps),
    )
    prepared = load_and_prepare_data(data_cfg)
    edge_index, graph_anchor_ids = build_anchor_similarity_edge_index(
        GraphConfig(
            project_root=project_root,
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimesGATv2ForecastModel(model_cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, data_cfg, prepared, edge_index.to(device), model, device


def _local_extra_metrics(rec_df: pd.DataFrame) -> Dict[str, float]:
    """从本地推荐结果中提取距离、等待、价格和隐私约束指标。"""
    if rec_df.empty:
        return {
            "avg_distance_m": 0.0,
            "avg_eta_pred": 0.0,
            "avg_estimated_price": 0.0,
            "privacy_k_satisfied": 0.0,
            "within_walk_limit": 0.0,
        }
    return {
        "avg_distance_m": float(rec_df["distance_m"].mean()) if "distance_m" in rec_df else 0.0,
        "avg_eta_pred": float(rec_df["eta_pred"].mean()) if "eta_pred" in rec_df else 0.0,
        "avg_estimated_price": float(rec_df["estimated_price"].mean()) if "estimated_price" in rec_df else 0.0,
        "privacy_k_satisfied": float(rec_df["privacy_k_satisfied"].astype(bool).mean()) if "privacy_k_satisfied" in rec_df else 0.0,
        "within_walk_limit": float(rec_df["within_walk_limit"].astype(bool).mean()) if "within_walk_limit" in rec_df else 0.0,
    }


def _topk_ids(values: np.ndarray, anchor_ids: List[str], k: int) -> List[str]:
    """按照分数从高到低返回前 ``k`` 个 anchor_id。

    ``values`` 与 ``anchor_ids`` 必须一一对应：第 i 个分数代表第 i 个 anchor 的预测值或真实值。
    当 ``k`` 大于 anchor 数量时，会自动截断为可用 anchor 数量。
    """

    k = min(k, len(anchor_ids))
    idx = np.argsort(values)[::-1][:k]
    return [anchor_ids[i] for i in idx]


def _local_candidate_ids(
    recommender: AnchorDemandRecommender,
    pickup_lon: float,
    pickup_lat: float,
    rec_df: pd.DataFrame,
) -> List[str]:
    """按推荐实际使用的隐私半径重建本地候选 anchor 集合。"""
    if rec_df.empty or "privacy_radius_m" not in rec_df:
        return rec_df["anchor_id"].tolist() if "anchor_id" in rec_df else []

    radius_m = float(rec_df["privacy_radius_m"].max())
    distances = recommender._haversine_m(
        recommender.anchor_df["anchor_lon"].to_numpy(dtype=float),
        recommender.anchor_df["anchor_lat"].to_numpy(dtype=float),
        pickup_lon,
        pickup_lat,
    )
    candidate_df = recommender.anchor_df.loc[distances <= radius_m, "anchor_id"]
    candidate_ids = candidate_df.astype(str).tolist()
    return candidate_ids or rec_df["anchor_id"].tolist()


def _candidate_true_topk(
    true_values: np.ndarray,
    anchor_ids: List[str],
    candidate_ids: List[str],
    k: int,
) -> List[str]:
    """在本地候选集合内按真实未来需求选 Top-K。"""
    candidate_set = set(candidate_ids)
    candidate_pairs = [
        (aid, float(value))
        for aid, value in zip(anchor_ids, true_values)
        if aid in candidate_set
    ]
    candidate_pairs.sort(key=lambda item: item[1], reverse=True)
    return [aid for aid, _ in candidate_pairs[:k]]


def _candidate_true_mean(
    true_values: np.ndarray,
    anchor_ids: List[str],
    candidate_ids: List[str],
) -> float:
    """计算本地候选集合内的平均真实需求。"""
    candidate_set = set(candidate_ids)
    values = [float(value) for aid, value in zip(anchor_ids, true_values) if aid in candidate_set]
    return float(np.mean(values)) if values else 0.0


def _dcg(ranked_ids: List[str], true_map: Dict[str, float], k: int) -> float:
    """计算推荐列表的 DCG（Discounted Cumulative Gain）。

    这里把某个 anchor 的真实需求量作为相关性 ``rel``：
    - 真实需求越高，相关性收益越大。
    - 排名越靠前，折扣越小，对总分贡献越大。

    该函数返回未归一化的 DCG，后续会与理想排序的 IDCG 相除得到 NDCG。
    """

    total = 0.0
    for i, aid in enumerate(ranked_ids[:k], start=1):
        rel = max(0.0, float(true_map.get(aid, 0.0)))
        total += (2.0**rel - 1.0) / np.log2(i + 1.0)
    return total


def _score_one(
    pred_ids: List[str],
    true_ids: List[str],
    true_values: np.ndarray,
    anchor_ids: List[str],
    k: int,
    extra_metrics: Dict[str, float] | None = None,
    local_candidate_mean: float = 0.0,
) -> Dict[str, float]:
    """计算单个测试窗口上的推荐指标。

    参数说明：
    - ``pred_ids``：某个推荐策略给出的 Top-K anchor 列表。
    - ``true_ids``：根据真实未来需求排序得到的真实 Top-K anchor 列表。
    - ``true_values``：当前预测目标时刻每个 anchor 的真实需求。
    - ``anchor_ids``：与 ``true_values`` 顺序一致的 anchor_id 列表。

    返回的字典会被 ``_aggregate`` 汇总，包含命中、Precision、Recall、NDCG、推荐点真实需求均值、
    理想 Top-K 真实需求均值以及全体 anchor 真实需求均值。
    """

    pred_set = set(pred_ids)
    true_set = set(true_ids)
    hits = len(pred_set & true_set)
    true_map = {aid: float(v) for aid, v in zip(anchor_ids, true_values)}
    dcg = _dcg(pred_ids, true_map, k)
    idcg = _dcg(true_ids, true_map, k)
    rec_true_mean = float(np.mean([true_map.get(aid, 0.0) for aid in pred_ids])) if pred_ids else 0.0
    oracle_true_mean = float(np.mean([true_map.get(aid, 0.0) for aid in true_ids])) if true_ids else 0.0
    global_mean = float(np.mean(true_values)) if len(true_values) else 0.0
    row = {
        "hit": 1.0 if hits > 0 else 0.0,
        "precision": hits / max(len(pred_ids), 1),
        "recall": hits / max(len(true_ids), 1),
        "ndcg": dcg / idcg if idcg > 0 else 0.0,
        "rec_true_mean": rec_true_mean,
        "oracle_true_mean": oracle_true_mean,
        "global_mean": global_mean,
        "local_candidate_mean": float(local_candidate_mean),
    }
    row.update(
        extra_metrics
        or {
            "avg_distance_m": 0.0,
            "avg_eta_pred": 0.0,
            "avg_estimated_price": 0.0,
            "privacy_k_satisfied": 0.0,
            "within_walk_limit": 0.0,
        }
    )
    return row


def _aggregate(name: str, rows: List[Dict[str, float]]) -> EvalResult:
    """把多个测试窗口的逐样本指标聚合成一个 ``EvalResult``。

    每个 ``row`` 来自 ``_score_one``，表示一个时间窗口上的评估结果。
    聚合方式为对各项指标取算术平均，并额外计算推荐点真实需求相对全体 anchor 均值的 lift。
    """

    if not rows:
        raise ValueError(f"{name} 没有可用评估样本。")

    avg = lambda key: float(np.mean([row[key] for row in rows]))
    global_mean = avg("global_mean")
    local_candidate_mean = avg("local_candidate_mean")
    rec_mean = avg("rec_true_mean")
    return EvalResult(
        name=name,
        hit_rate_at_k=avg("hit"),
        precision_at_k=avg("precision"),
        recall_at_k=avg("recall"),
        ndcg_at_k=avg("ndcg"),
        avg_true_demand_in_rec=rec_mean,
        avg_true_demand_oracle_topk=avg("oracle_true_mean"),
        avg_all_anchor_demand=global_mean,
        lift_vs_global_mean=(rec_mean / global_mean) if global_mean > 0 else 0.0,
        lift_vs_local_candidate_mean=(rec_mean / local_candidate_mean) if local_candidate_mean > 0 else 0.0,
        avg_distance_m=avg("avg_distance_m"),
        avg_eta_pred=avg("avg_eta_pred"),
        avg_estimated_price=avg("avg_estimated_price"),
        privacy_k_satisfied_rate=avg("privacy_k_satisfied"),
        within_walk_limit_rate=avg("within_walk_limit"),
        sample_count=len(rows),
    )


def evaluate(args: argparse.Namespace) -> List[EvalResult]:
    """在测试集上评估模型推荐与两个简单基线。

    评估对象包括：
    - ``model``：使用训练好的 TimesGATv2 模型预测未来需求后推荐。
    - ``history_mean``：使用 lookback 窗口内历史平均上车量作为分数推荐。
    - ``last_value``：使用最近一个时间片的上车量作为分数推荐。

    如果命令行传入当前位置经纬度，会调用 ``AnchorDemandRecommender`` 做本地推荐；
    否则直接在全局 anchor 中按分数取 Top-K。每个测试窗口都会和真实未来需求 Top-K 比较，
    最后返回三种策略的聚合指标。
    """

    project_root = Path(args.project_root)
    _, data_cfg, prepared, edge_index, model, device = _build_context(args)
    splits = build_window_splits(data_cfg, prepared)
    test_indices = splits["test"].sample_indices
    pickup_idx = prepared.dynamic_columns.index("pickup_cnt") if "pickup_cnt" in prepared.dynamic_columns else 0

    use_local = args.pickup_lon is not None and args.pickup_lat is not None
    recommender = None
    if use_local:
        rec_cfg = RecommendationConfig(project_root=project_root, model_ckpt=Path(args.model_ckpt))
        rec_cfg.ranking.top_k = args.top_k
        rec_cfg.ranking.candidate_radius_m = args.candidate_radius_m
        rec_cfg.ranking.max_walk_radius_m = args.candidate_radius_m
        rec_cfg.ranking.min_privacy_radius_m = min(
            rec_cfg.ranking.min_privacy_radius_m,
            args.candidate_radius_m,
        )
        recommender = AnchorDemandRecommender(rec_cfg)
        eval_anchor_set = set(prepared.anchor_ids)
        recommender.anchor_df = recommender.anchor_df[
            recommender.anchor_df["anchor_id"].astype(str).isin(eval_anchor_set)
        ].reset_index(drop=True)

    model_rows: List[Dict[str, float]] = []
    hist_rows: List[Dict[str, float]] = []
    last_rows: List[Dict[str, float]] = []

    for start in test_indices:
        end = start + data_cfg.lookback
        target_end = end + data_cfg.horizon

        x_dyn = prepared.dynamic_tensor[start:end].unsqueeze(0).to(device)
        x_static = prepared.static_tensor.to(device)
        with torch.no_grad():
            pred_dict = model(x_dyn, x_static, edge_index)

        demand_pred = pred_dict["demand"][0, 0].detach().cpu().numpy()
        eta_pred = pred_dict["eta"][0, 0].detach().cpu().numpy() if "eta" in pred_dict else None
        supply_pred = pred_dict["supply"][0, 0].detach().cpu().numpy() if "supply" in pred_dict else None
        true_values = prepared.target_tensors["demand"][end:target_end][0].detach().cpu().numpy()

        if data_cfg.use_log1p_target:
            demand_pred = np.expm1(demand_pred)
            true_values = np.expm1(true_values)
        demand_pred = np.maximum(demand_pred, 0.0)
        true_values = np.maximum(true_values, 0.0)
        if eta_pred is not None:
            eta_pred = np.maximum(eta_pred, 0.0)
        if supply_pred is not None:
            supply_pred = np.maximum(supply_pred, 1.0)

        hist_pred = prepared.dynamic_tensor[start:end, :, pickup_idx].mean(dim=0).detach().cpu().numpy()
        last_pred = prepared.dynamic_tensor[end - 1, :, pickup_idx].detach().cpu().numpy()
        extra_model = None
        extra_hist = None
        extra_last = None
        local_candidate_mean = 0.0

        if use_local and recommender is not None:
            supply_map = recommender.anchor_df.set_index("anchor_id")["point_count"].astype(float).to_dict()
            base_supply = np.array(
                [max(1.0, np.sqrt(float(supply_map.get(anchor_id, 1.0)))) for anchor_id in prepared.anchor_ids],
                dtype=float,
            )
            model_supply = supply_pred if supply_pred is not None else base_supply
            pred_df = pd.DataFrame(
                {
                    "anchor_id": prepared.anchor_ids,
                    "demand_pred": demand_pred,
                    "supply_pred": model_supply,
                    "eta_pred": eta_pred if eta_pred is not None else np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_wait_min),
                    "speed_pred": np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_speed_kmh),
                }
            )
            hist_df = pd.DataFrame(
                {
                    "anchor_id": prepared.anchor_ids,
                    "demand_pred": hist_pred,
                    "supply_pred": base_supply,
                    "eta_pred": np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_wait_min),
                    "speed_pred": np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_speed_kmh),
                }
            )
            last_df = pd.DataFrame(
                {
                    "anchor_id": prepared.anchor_ids,
                    "demand_pred": last_pred,
                    "supply_pred": base_supply,
                    "eta_pred": np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_wait_min),
                    "speed_pred": np.full(len(prepared.anchor_ids), recommender.cfg.pricing.fallback_speed_kmh),
                }
            )
            rec_model_df = recommender.recommend((args.pickup_lon, args.pickup_lat), prediction_df=pred_df)
            rec_hist_df = recommender.recommend((args.pickup_lon, args.pickup_lat), prediction_df=hist_df)
            rec_last_df = recommender.recommend((args.pickup_lon, args.pickup_lat), prediction_df=last_df)
            rec_model_ids = rec_model_df["anchor_id"].tolist()
            rec_hist_ids = rec_hist_df["anchor_id"].tolist()
            rec_last_ids = rec_last_df["anchor_id"].tolist()
            local_candidate_ids = _local_candidate_ids(recommender, args.pickup_lon, args.pickup_lat, rec_model_df)
            true_ids = _candidate_true_topk(true_values, prepared.anchor_ids, local_candidate_ids, args.top_k)
            local_candidate_mean = _candidate_true_mean(true_values, prepared.anchor_ids, local_candidate_ids)
            extra_model = _local_extra_metrics(rec_model_df)
            extra_hist = _local_extra_metrics(rec_hist_df)
            extra_last = _local_extra_metrics(rec_last_df)
        else:
            true_ids = _topk_ids(true_values, prepared.anchor_ids, args.top_k)
            rec_model_ids = _topk_ids(demand_pred, prepared.anchor_ids, args.top_k)
            rec_hist_ids = _topk_ids(hist_pred, prepared.anchor_ids, args.top_k)
            rec_last_ids = _topk_ids(last_pred, prepared.anchor_ids, args.top_k)

        model_rows.append(_score_one(rec_model_ids, true_ids, true_values, prepared.anchor_ids, args.top_k, extra_model, local_candidate_mean))
        hist_rows.append(_score_one(rec_hist_ids, true_ids, true_values, prepared.anchor_ids, args.top_k, extra_hist, local_candidate_mean))
        last_rows.append(_score_one(rec_last_ids, true_ids, true_values, prepared.anchor_ids, args.top_k, extra_last, local_candidate_mean))

    suffix = "_local" if use_local else "_global"
    return [
        _aggregate(f"model{suffix}", model_rows),
        _aggregate(f"history_mean{suffix}", hist_rows),
        _aggregate(f"last_value{suffix}", last_rows),
    ]


def main() -> None:
    """命令行入口：执行评估，打印并保存结果表。"""

    args = parse_args()
    results = evaluate(args)
    df = pd.DataFrame([result.__dict__ for result in results])

    project_root = Path(args.project_root)
    output_dir = project_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{args.output_name}.csv"
    txt_path = output_dir / f"{args.output_name}.txt"

    table_text = df.to_string(index=False)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    txt_path.write_text("推荐评估结果\n" + "=" * 100 + "\n" + table_text + "\n", encoding="utf-8")

    print("=" * 100)
    print("推荐评估结果")
    print(table_text)
    print(f"已保存 CSV: {csv_path}")
    print(f"已保存 TXT: {txt_path}")


if __name__ == "__main__":
    main()
