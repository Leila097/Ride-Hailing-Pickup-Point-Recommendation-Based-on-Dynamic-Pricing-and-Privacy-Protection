from __future__ import annotations

"""train.py

训练入口脚本。
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import gc
import faulthandler

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from dataset import DataConfig, build_window_splits, load_and_prepare_data, summarize_prepared_data
from graph_builder import GraphConfig, build_anchor_similarity_edge_index, summarize_graph
from model import ModelConfig, TimesGATv2ForecastModel


faulthandler.enable()

# Windows 上 PyTorch CPU 的 oneDNN/MKLDNN 卷积偶发会直接触发 access violation（native 硬崩溃）。
# 这些设置不改变模型“逻辑”，只是在后端实现上更保守，优先保证稳定性。
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.mkldnn.enabled = False


@dataclass
class LossConfig:
    """训练损失配置。"""

    use_log1p_target: bool = False
    demand_loss_alpha: float = 3.0
    rank_loss_weight: float = 0.2
    rank_top_k: int = 5
    rank_neg_k: int = 20
    rank_margin: float = 0.1


def weighted_demand_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    use_log1p_target: bool,
) -> torch.Tensor:
    """对高需求 anchor 赋予更高权重的 demand 回归损失。"""
    if alpha <= 0:
        return nn.functional.mse_loss(pred, target)

    with torch.no_grad():
        demand_scale = torch.expm1(target).clamp_min(0.0) if use_log1p_target else target.clamp_min(0.0)
        sample_mean = demand_scale.mean(dim=-1, keepdim=True).clamp_min(1.0)
        weights = 1.0 + alpha * torch.log1p(demand_scale / sample_mean)

    return (weights * (pred - target).pow(2)).mean()


def topk_pairwise_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    top_k: int,
    neg_k: int,
    margin: float,
) -> torch.Tensor:
    """鼓励真实 Top-K anchor 的预测分数高于低需求 anchor。"""
    if top_k <= 0 or neg_k <= 0:
        return pred.new_tensor(0.0)

    batch_size, horizon, num_nodes = pred.shape
    pos_k = min(top_k, num_nodes)
    neg_k = min(neg_k, num_nodes)
    losses: list[torch.Tensor] = []

    for batch_idx in range(batch_size):
        for horizon_idx in range(horizon):
            pred_slice = pred[batch_idx, horizon_idx]
            target_slice = target[batch_idx, horizon_idx]
            if torch.count_nonzero(target_slice > 0).item() == 0:
                continue

            pos_idx = torch.topk(target_slice, k=pos_k, largest=True).indices
            neg_idx = torch.topk(target_slice, k=neg_k, largest=False).indices
            pos_scores = pred_slice[pos_idx].unsqueeze(1)
            neg_scores = pred_slice[neg_idx].unsqueeze(0)
            losses.append(torch.relu(float(margin) - pos_scores + neg_scores).mean())

    if not losses:
        return pred.new_tensor(0.0)
    return torch.stack(losses).mean()


def build_task_loss_weights(
    task_names: tuple[str, ...] | list[str],
    eta_loss_weight: float,
    supply_loss_weight: float,
) -> dict[str, float]:
    """为每个预测任务生成损失权重。

    模型同时预测多个目标，例如 `demand` 和 `eta`。默认每个任务权重都是 1，
    但 `eta` 的数值尺度和需求量可能差别较大，所以单独开放 `eta_loss_weight`，
    方便在训练时调节它对总损失的影响。
    """
    weights = {task: 1.0 for task in task_names}
    if "eta" in weights:
        weights["eta"] = eta_loss_weight
    if "supply" in weights:
        weights["supply"] = supply_loss_weight
    return weights


def build_loss_fn(task_name: str) -> nn.Module:
    """根据任务类型选择损失函数。

    `eta` 使用 SmoothL1Loss，是因为等待时间里通常会有少量异常值，
    SmoothL1Loss 比 MSE 对异常值更稳；其他连续值预测任务默认使用 MSELoss。
    """
    if task_name == "eta":
        return nn.SmoothL1Loss()
    return nn.MSELoss()


def format_metrics(metrics: dict[str, float], prefix: str) -> str:
    """把损失指标整理成一行适合打印的文本。

    `prefix` 用来区分训练集、验证集和测试集，例如输出 `train_total=...`。
    总损失会排在最前面，便于快速观察模型整体是否在收敛。
    """
    ordered_keys = ["total"] + sorted(key for key in metrics if key != "total")
    return " ".join(
        f"{prefix}_{key}={metrics[key]:.6f}"
        for key in ordered_keys
        if key in metrics
    )


def parse_args() -> argparse.Namespace:
    """读取命令行参数，集中管理训练配置。

    默认值采用较保守的设置，优先保证普通电脑也能跑起来；如果机器内存充足，
    可以手动调大 `batch-size`、`hidden-dim`、`lookback` 或 `top-similar`。
    """
    parser = argparse.ArgumentParser(description="训练 TimesNet + GATv2 多任务预测模型")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parent))
    parser.add_argument(
        "--model-output",
        type=str,
        default="best_times_gatv2_model.pt",
        help="最优模型保存文件名或路径；默认保存到 best_times_gatv2_model.pt。",
    )
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--top-similar", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--use-log1p-target", action="store_true")
    parser.add_argument("--eta-loss-weight", type=float, default=0.1)
    parser.add_argument("--supply-loss-weight", type=float, default=0.5)
    parser.add_argument("--demand-loss-alpha", type=float, default=3.0)
    parser.add_argument("--rank-loss-weight", type=float, default=0.2)
    parser.add_argument("--rank-top-k", type=int, default=5)
    parser.add_argument("--rank-neg-k", type=int, default=20)
    parser.add_argument("--rank-margin", type=float, default=0.1)
    parser.add_argument(
        "--select-metric",
        type=str,
        default="val_demand",
        choices=["val_total", "val_demand", "train_total", "train_demand"],
        help="选择保存最优模型的指标；推荐任务默认优先看验证集 demand loss。",
    )
    parser.add_argument(
        "--disable-fft-periods",
        action="store_true",
        help="关闭 FFT 自动找周期，改用固定周期；内存紧张或训练不稳定时可以开启。",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="只训练前 N 个 batch；0 表示使用全部训练数据，内存紧张或快速试跑时可设为较小值。",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=0,
        help="验证/测试最多评估 N 个 batch；0 表示完整评估。",
    )
    parser.add_argument("--use-cache", action="store_true", help="启用预处理数据缓存，避免每次重复读取大 CSV。")
    parser.add_argument("--rebuild-cache", action="store_true", help="忽略已有缓存，重新读取 CSV 并生成缓存。")
    parser.add_argument("--max-anchors", type=int, default=0, help="只使用前 N 个 anchor；0 表示使用全部 anchor。")
    parser.add_argument("--max-timestamps", type=int, default=0, help="只使用前 N 个时间片；0 表示使用全部时间片。")
    return parser.parse_args()


def compute_multitask_loss(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    task_loss_weights: dict[str, float],
    loss_cfg: LossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算一个 batch 的多任务总损失和各任务损失。"""
    loss_items: dict[str, float] = {}
    total_loss: torch.Tensor | None = None

    for task_name, target_tensor in targets.items():
        if task_name not in preds:
            raise KeyError(f"模型输出中缺少任务 {task_name!r}")

        if task_name == "demand":
            task_loss = weighted_demand_mse_loss(
                preds[task_name],
                target_tensor,
                alpha=loss_cfg.demand_loss_alpha,
                use_log1p_target=loss_cfg.use_log1p_target,
            )
            loss_items[task_name] = float(task_loss.item())

            if loss_cfg.rank_loss_weight > 0:
                rank_loss = topk_pairwise_ranking_loss(
                    preds[task_name],
                    target_tensor,
                    top_k=loss_cfg.rank_top_k,
                    neg_k=loss_cfg.rank_neg_k,
                    margin=loss_cfg.rank_margin,
                )
                task_loss = task_loss + loss_cfg.rank_loss_weight * rank_loss
                loss_items["demand_rank"] = float(rank_loss.item())
                loss_items["demand_with_rank"] = float(task_loss.item())
        else:
            criterion = build_loss_fn(task_name)
            task_loss = criterion(preds[task_name], target_tensor)
            loss_items[task_name] = float(task_loss.item())

        weighted_loss = task_loss * float(task_loss_weights.get(task_name, 1.0))
        total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss

    if total_loss is None:
        raise ValueError("当前 batch 没有可用目标任务。")

    loss_items["total"] = float(total_loss.item())
    return total_loss, loss_items


def collate_window_batch(samples: list[dict[str, torch.Tensor]]) -> dict[str, object]:
    """把多个滑动窗口样本合成一个 batch。

    动态特征和目标值每个样本都不同，需要正常堆叠；静态特征对所有样本相同，
    这里只保留一份，避免 DataLoader 把同一份静态特征复制 `batch_size` 次导致内存浪费。
    """
    return {
        "x_dyn": torch.stack([sample["x_dyn"] for sample in samples], dim=0),
        "x_static": samples[0]["x_static"],
        "targets": {
            name: torch.stack([sample["targets"][name] for sample in samples], dim=0)
            for name in samples[0]["targets"]
        },
    }


def prepare_batch(
    batch: dict[str, object],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """把 batch 中的张量移动到训练设备。

    训练和验证都需要这一步，所以单独封装，避免在多个循环里重复写相同逻辑。
    如果旧的 DataLoader 传入了三维静态特征，这里也会兼容性地取第一份。
    """
    x_dyn = batch["x_dyn"].to(device)
    x_static = batch["x_static"]
    if x_static.dim() == 3:
        x_static = x_static[0]
    x_static = x_static.to(device)
    targets = {
        name: tensor.to(device)
        for name, tensor in batch["targets"].items()
    }
    return x_dyn, x_static, targets


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    edge_index: torch.Tensor,
    device: torch.device,
    task_loss_weights: dict[str, float],
    loss_cfg: LossConfig,
    max_batches: int = 0,
) -> dict[str, float]:
    """在验证集或测试集上评估模型。

    评估阶段不更新参数，因此使用 `torch.no_grad()` 节省显存/内存。
    `max_batches` 用于内存紧张或快速试跑时限制评估数据量，设为 0 表示完整评估。
    """
    model.eval()
    totals: dict[str, float] = {}
    total_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            if max_batches > 0 and batch_idx > max_batches:
                break

            x_dyn, x_static, targets = prepare_batch(batch, device)

            preds = model(x_dyn, x_static, edge_index)
            _, loss_items = compute_multitask_loss(preds, targets, task_loss_weights, loss_cfg)
            bs = x_dyn.size(0)
            for key, value in loss_items.items():
                totals[key] = totals.get(key, 0.0) + float(value) * bs
            total_count += bs

    denom = max(total_count, 1)
    return {key: value / denom for key, value in totals.items()}


def select_model_score(
    select_metric: str,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    has_val_split: bool,
) -> float:
    """根据指定指标返回用于保存最佳模型的分数，越小越好。"""
    metric_source, _, metric_name = select_metric.partition("_")
    if metric_source == "val" and has_val_split and metric_name in val_metrics:
        return val_metrics[metric_name]
    if metric_source == "train" and metric_name in train_metrics:
        return train_metrics[metric_name]
    if has_val_split:
        return val_metrics.get("demand", val_metrics["total"])
    return train_metrics.get("demand", train_metrics["total"])


def main() -> None:
    """训练脚本主流程。

    流程包括：读取参数、加载数据、构建空间图、初始化模型、训练与验证、
    保存验证集表现最好的模型，最后在测试集上输出最终指标。
    """
    faulthandler.enable()
    args = parse_args()
    project_root = Path(args.project_root)

    data_cfg = DataConfig(
        project_root=project_root,
        lookback=args.lookback,
        horizon=args.horizon,
        use_log1p_target=args.use_log1p_target,
        use_cache=args.use_cache,
        rebuild_cache=args.rebuild_cache,
        max_anchors=args.max_anchors,
        max_timestamps=args.max_timestamps,
    )
    prepared = load_and_prepare_data(data_cfg)
    print("=" * 80)
    print("数据检查完成")
    data_summary = summarize_prepared_data(prepared)
    print(f"锚点数量: {data_summary['num_anchors']}")
    print(f"时间片数量: {data_summary['num_timestamps']}")
    print(f"动态特征: {len(prepared.dynamic_columns)} 个")
    print(f"静态特征: {len(prepared.static_columns)} 个")
    print(f"预测目标: {', '.join(prepared.target_tensors.keys())}")

    split_datasets = build_window_splits(data_cfg, prepared)
    train_loader = DataLoader(
        split_datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_window_batch,
    )
    val_loader = DataLoader(
        split_datasets["val"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_window_batch,
    )
    test_loader = DataLoader(
        split_datasets["test"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_window_batch,
    )
    print(
        "数据集划分 "
        f"train={len(split_datasets['train'])} "
        f"val={len(split_datasets['val'])} "
        f"test={len(split_datasets['test'])} "
        f"batch_size={args.batch_size}"
    )

    graph_cfg = GraphConfig(project_root=project_root, top_similar=args.top_similar)
    edge_index, graph_anchor_ids = build_anchor_similarity_edge_index(graph_cfg, prepared.anchor_ids)
    graph_info = summarize_graph(edge_index, len(graph_anchor_ids))
    print("=" * 80)
    print("空间图检查完成")
    print(f"节点数量: {graph_info['num_nodes']}")
    print(f"边数量: {graph_info['num_edges']}")
    print(f"平均相似锚点数: {graph_info['avg_out_degree']:.2f}")

    if graph_anchor_ids != prepared.anchor_ids:
        raise ValueError("图中的 anchor 顺序与时序数据不一致。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    edge_index = edge_index.to(device)

    model_cfg = ModelConfig(
        dynamic_input_dim=prepared.dynamic_tensor.shape[-1],
        static_input_dim=prepared.static_tensor.shape[-1],
        hidden_dim=args.hidden_dim,
        timesnet_dim=args.hidden_dim,
        horizon=args.horizon,
        output_tasks=tuple(prepared.target_tensors.keys()),
        use_fft_periods=not args.disable_fft_periods,
    )
    model = TimesGATv2ForecastModel(model_cfg).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    task_loss_weights = build_task_loss_weights(
        list(prepared.target_tensors.keys()),
        args.eta_loss_weight,
        args.supply_loss_weight,
    )
    loss_cfg = LossConfig(
        use_log1p_target=args.use_log1p_target,
        demand_loss_alpha=args.demand_loss_alpha,
        rank_loss_weight=args.rank_loss_weight,
        rank_top_k=args.rank_top_k,
        rank_neg_k=args.rank_neg_k,
        rank_margin=args.rank_margin,
    )
    has_val_split = len(split_datasets["val"]) > 0

    best_score = float("inf")
    best_state = None

    print("=" * 80)
    print("开始训练")
    print(
        "训练配置: "
        f"epochs={args.epochs}, batch_size={args.batch_size}, "
        f"lookback={args.lookback}, hidden_dim={args.hidden_dim}, "
        f"top_similar={args.top_similar}, eta_loss_weight={args.eta_loss_weight}, "
        f"rank_loss_weight={args.rank_loss_weight}, select_metric={args.select_metric}"
    )
    if args.max_train_batches > 0:
        print(f"本次只训练前 {args.max_train_batches} 个 batch。")
    if args.max_eval_batches > 0:
        print(f"验证和测试最多评估前 {args.max_eval_batches} 个 batch。")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_metric_sums: dict[str, float] = {}
        train_count = 0

        for batch_idx, batch in enumerate(train_loader, start=1):
            if args.max_train_batches > 0 and batch_idx > args.max_train_batches:
                break

            x_dyn, x_static, targets = prepare_batch(batch, device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(x_dyn, x_static, edge_index)
            loss, loss_items = compute_multitask_loss(preds, targets, task_loss_weights, loss_cfg)
            loss.backward()
            optimizer.step()

            bs = x_dyn.size(0)
            for key, value in loss_items.items():
                train_metric_sums[key] = train_metric_sums.get(key, 0.0) + float(value) * bs
            train_count += bs

        train_metrics = {
            key: value / max(train_count, 1)
            for key, value in train_metric_sums.items()
        }
        val_metrics = (
            evaluate(model, val_loader, edge_index, device, task_loss_weights, loss_cfg, args.max_eval_batches)
            if has_val_split
            else {"total": float("nan")}
        )
        print(
            f"第 {epoch}/{args.epochs} 轮完成 | "
            f"训练 {format_metrics(train_metrics, 'train')} | "
            f"验证 {format_metrics(val_metrics, 'val')}"
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        selection_score = select_model_score(args.select_metric, train_metrics, val_metrics, has_val_split)
        if selection_score < best_score:
            best_score = selection_score
            best_state = {
                "model_state_dict": model.state_dict(),
                "model_config": asdict(model_cfg),
                "data_config": {
                    "lookback": data_cfg.lookback,
                    "horizon": data_cfg.horizon,
                    "use_log1p_target": data_cfg.use_log1p_target,
                },
                "graph_config": {"graph_type": "anchor_similarity", "top_similar": graph_cfg.top_similar},
                "dynamic_columns": prepared.dynamic_columns,
                "static_columns": prepared.static_columns,
                "target_columns": prepared.target_columns,
                "output_tasks": list(prepared.target_tensors.keys()),
                "eta_loss_weight": args.eta_loss_weight,
                "supply_loss_weight": args.supply_loss_weight,
                "task_loss_weights": task_loss_weights,
                "loss_config": asdict(loss_cfg),
                "selection_metric": args.select_metric,
                "selection_score": selection_score,
                "weather_mapping": prepared.weather_mapping,
                "anchor_ids": prepared.anchor_ids,
            }

    if best_state is not None:
        model.load_state_dict(best_state["model_state_dict"])
        output_path = Path(args.model_output)
        if not output_path.is_absolute():
            output_path = project_root / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, output_path)
        print(f"已保存最优模型: {output_path}")

    test_metrics = evaluate(model, test_loader, edge_index, device, task_loss_weights, loss_cfg, args.max_eval_batches)
    print(f"测试集 {format_metrics(test_metrics, 'test')}")


if __name__ == "__main__":
    main()
