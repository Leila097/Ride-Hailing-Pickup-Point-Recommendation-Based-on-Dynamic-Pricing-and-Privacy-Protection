#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
visualize_project.py

这个脚本用于为当前毕业设计项目批量生成核心可视化图，
主要服务于“锚点构建合理性分析”和“锚点需求时空规律展示”。

它会自动读取项目中已经预处理好的结果文件，包括：
- `processed_data/anchors.csv`
- `processed_data/order_pickup_with_anchor.csv`
- `processed_data/anchor_neighborhood_stats.csv`
- `processed_data/anchor_ts.csv`（如果存在）

脚本生成的图主要包括：
1. 原始上车点空间密度图
2. Anchor 空间分布图
3. Anchor 规模分布图
4. Anchor 累计贡献率图
5. 全局 24 小时需求曲线
6. Top Anchor × Hour 热力图
7. 典型 Anchor 日变化曲线
8. 工作日 / 周末需求对比图
9. 邻域聚类统计图

所有图片默认输出到 `figures/` 目录，
同时会额外生成一个 `visualization_summary.txt` 摘要文件，
用于记录 anchor 数量、订单规模和全局高峰小时等关键信息。
"""

from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


@dataclass(frozen=True)
class Config:
    anchors_csv: Path = Path("processed_data") / "anchors.csv"
    orders_csv: Path = Path("processed_data") / "order_pickup_with_anchor.csv"
    stats_csv: Path = Path("processed_data") / "anchor_neighborhood_stats.csv"
    anchor_ts_csv: Path = Path("processed_data") / "anchor_ts.csv"
    output_dir: Path = Path("figures")


def project_root() -> Path:
    return Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成项目可视化图")
    p.add_argument("--top-n", type=int, default=30)
    p.add_argument("--curve-top-k", type=int, default=6)
    p.add_argument("--sample-orders", type=int, default=120000)
    p.add_argument("--output-dir", type=str, default="figures")
    return p.parse_args()


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    font_candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\Deng.ttf"),
    ]
    font_path = next((path for path in font_candidates if path.exists()), None)

    if font_path is not None:
        font_manager.fontManager.addfont(str(font_path))
        font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [font_name, "Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    else:
        available_fonts = {f.name for f in font_manager.fontManager.ttflist}
        preferred_fonts = ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
        font_name = next((name for name in preferred_fonts if name in available_fonts), "DejaVu Sans")
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [font_name, *preferred_fonts]

    plt.rcParams["axes.unicode_minus"] = False

def savefig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存: {path}")


def detect_pickup_cols(df: pd.DataFrame) -> tuple[str, str]:
    # 兼容前处理阶段可能出现的不同上车经纬度字段名。
    for lon, lat in [("slo", "sla"), ("start_longitude", "start_latitude"), ("pickup_longitude", "pickup_latitude")]:
        if lon in df.columns and lat in df.columns:
            return lon, lat
    raise KeyError("无法识别上车经纬度列")


def load_orders(path: Path) -> pd.DataFrame:
    # 订单表字段很多，这里只读取画图真正需要的列，避免后续图形阶段内存压力过大。
    df = pd.read_csv(path)
    lon, lat = detect_pickup_cols(df)
    cols = [lon, lat] + [c for c in ["pickup_anchor_id", "daytype", "hour", "accept_order_time", "pickup_time", "trip_start_time"] if c in df.columns]
    df = df[cols].copy()
    df[lon] = pd.to_numeric(df[lon], errors="coerce")
    df[lat] = pd.to_numeric(df[lat], errors="coerce")
    df = df[df[lon].notna() & df[lat].notna()].rename(columns={lon: "pickup_lon", lat: "pickup_lat"})

    # 如果订单表里没有现成的 hour/daytype，就尝试从时间列里回推，保证脚本开箱即用。
    if "hour" not in df.columns:
        for c in ["pickup_time", "accept_order_time", "trip_start_time"]:
            if c in df.columns:
                t = pd.to_datetime(df[c], errors="coerce")
                df["hour"] = t.dt.hour
                df["daytype"] = np.where((t.dt.dayofweek + 1).isin([6, 7]), "周末", "工作日")
                break
    return df


def load_ts(ts_path: Path, orders_df: pd.DataFrame) -> pd.DataFrame:
    # 优先使用标准化后的 anchor 时序表；这是后续热力图和曲线图最稳定的数据来源。
    if ts_path.exists():
        ts = pd.read_csv(ts_path, usecols=["anchor_id", "hour", "daytype", "pickup_cnt"])
        ts["hour"] = pd.to_numeric(ts["hour"], errors="coerce")
        ts["pickup_cnt"] = pd.to_numeric(ts["pickup_cnt"], errors="coerce").fillna(0)
        return ts.dropna(subset=["anchor_id", "hour"])

    # 如果还没生成 anchor_ts.csv，则从订单表回退聚合，保证最基本的时间图仍能画出来。
    df = orders_df.copy()
    if "pickup_anchor_id" not in df.columns or "hour" not in df.columns:
        raise RuntimeError("缺少 anchor_ts.csv，且无法从订单表回退构建时序")
    if "daytype" not in df.columns:
        df["daytype"] = "未知"
    ts = df[df["pickup_anchor_id"].notna()].groupby(["pickup_anchor_id", "hour", "daytype"], as_index=False).size()
    return ts.rename(columns={"pickup_anchor_id": "anchor_id", "size": "pickup_cnt"})


def plot_raw_density(orders: pd.DataFrame, out: Path, sample_n: int) -> None:
    # 用 hexbin 代替纯散点，适合高密度订单点云，能更直观看出空间集聚性。
    df = orders[["pickup_lon", "pickup_lat"]].dropna()
    if len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)
    fig, ax = plt.subplots(figsize=(9, 7))
    hb = ax.hexbin(df["pickup_lon"], df["pickup_lat"], gridsize=70, cmap="YlOrRd", mincnt=1)
    fig.colorbar(hb, ax=ax, label="订单密度")
    ax.set_title("原始上车点空间密度图")
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    savefig(fig, out / "01_raw_pickup_density.png")


def plot_anchor_map(anchors: pd.DataFrame, out: Path) -> None:
    # 点大小和颜色同时映射 point_count，用于突出核心 anchor 与普通 anchor 的差异。
    fig, ax = plt.subplots(figsize=(9, 7))
    s = np.sqrt(anchors["point_count"].clip(lower=1)) * 1.5
    sc = ax.scatter(anchors["anchor_lon"], anchors["anchor_lat"], s=s, c=anchors["point_count"], cmap="viridis", alpha=0.8, edgecolors="white", linewidths=0.3)
    fig.colorbar(sc, ax=ax, label="Anchor 订单量")
    ax.set_title("Anchor 空间分布图")
    ax.set_xlabel("经度")
    ax.set_ylabel("纬度")
    savefig(fig, out / "02_anchor_spatial_distribution.png")


def plot_anchor_size(anchors: pd.DataFrame, out: Path) -> None:
    # 左图看整体分布，右图看长尾结构；两张图合起来更适合说明 anchor 规模差异。
    cnt = anchors["point_count"].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].hist(cnt, bins=35, color="#4C78A8", edgecolor="white")
    axes[0].set_title("Anchor 规模分布")
    axes[0].set_xlabel("point_count")
    axes[0].set_ylabel("anchor 数量")
    axes[1].plot(np.arange(1, len(cnt) + 1), np.sort(cnt.values)[::-1], color="#E45756", linewidth=2)
    axes[1].set_title("Anchor 规模排序曲线")
    axes[1].set_xlabel("排名")
    axes[1].set_ylabel("point_count")
    savefig(fig, out / "03_anchor_size_distribution.png")


def plot_anchor_cumulative_contribution(anchors: pd.DataFrame, out: Path) -> None:
    cnt = np.sort(anchors["point_count"].astype(float).clip(lower=0).values)[::-1]
    if len(cnt) == 0 or cnt.sum() <= 0:
        return
    rank_pct = np.arange(1, len(cnt) + 1) / len(cnt) * 100
    cum_pct = np.cumsum(cnt) / cnt.sum() * 100

    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.plot(rank_pct, cum_pct, color="#E45756", linewidth=2.4)
    ax.fill_between(rank_pct, cum_pct, alpha=0.18, color="#E45756")
    ax.axhline(80, color="#4C78A8", linestyle="--", linewidth=1.4, label="80% 订单量")
    ax.axvline(20, color="#54A24B", linestyle="--", linewidth=1.4, label="20% Anchor")
    ax.set_title("Anchor 累计订单贡献率")
    ax.set_xlabel("Anchor 排名占比（%）")
    ax.set_ylabel("累计订单占比（%）")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.legend()
    savefig(fig, out / "04_anchor_cumulative_contribution.png")


def plot_global_hourly_demand(ts: pd.DataFrame, out: Path) -> None:
    hourly = ts.groupby("hour")["pickup_cnt"].sum().reindex(range(24), fill_value=0)
    if hourly.sum() <= 0:
        return
    peak_hour = int(hourly.idxmax())
    peak_value = float(hourly.max())

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(hourly.index, hourly.values, marker="o", color="#4C78A8", linewidth=2.4)
    ax.scatter([peak_hour], [peak_value], color="#E45756", s=80, zorder=3, label=f"高峰小时: {peak_hour}:00")
    ax.annotate(
        f"{peak_hour}:00\n{int(peak_value)} 单",
        xy=(peak_hour, peak_value),
        xytext=(peak_hour + 1, peak_value),
        arrowprops={"arrowstyle": "->", "color": "#E45756"},
        fontsize=10,
    )
    ax.set_title("全局 24 小时上车需求变化")
    ax.set_xlabel("小时")
    ax.set_ylabel("订单量")
    ax.set_xticks(np.arange(24))
    ax.legend()
    savefig(fig, out / "05_global_hourly_demand.png")


def plot_hour_heatmap(ts: pd.DataFrame, out: Path, top_n: int) -> None:
    # 只保留高频 anchor，避免热力图过长难读，也更符合论文里“展示典型规律”的需求。
    top_ids = ts.groupby("anchor_id")["pickup_cnt"].sum().sort_values(ascending=False).head(top_n).index.tolist()
    mat = ts[ts["anchor_id"].isin(top_ids)].groupby(["anchor_id", "hour"], as_index=False)["pickup_cnt"].sum().pivot(index="anchor_id", columns="hour", values="pickup_cnt").fillna(0)
    mat = mat.reindex(columns=list(range(24)), fill_value=0)
    fig, ax = plt.subplots(figsize=(12, max(7, len(mat) * 0.28)))
    im = ax.imshow(mat.values, aspect="auto", cmap="YlGnBu")
    fig.colorbar(im, ax=ax, label="订单量")
    ax.set_title(f"Top {min(top_n, len(mat))} Anchor × Hour 热力图")
    ax.set_xlabel("小时")
    ax.set_ylabel("Anchor ID")
    ax.set_xticks(np.arange(24))
    ax.set_yticks(np.arange(len(mat.index)))
    ax.set_yticklabels(mat.index.tolist(), fontsize=8)
    savefig(fig, out / "06_anchor_hour_heatmap.png")


def plot_daily_curves(ts: pd.DataFrame, out: Path, top_k: int) -> None:
    # 用少量典型 anchor 画小时曲线，比把所有 anchor 都堆到一张图里更清楚。
    top_ids = ts.groupby("anchor_id")['pickup_cnt'].sum().sort_values(ascending=False).head(top_k).index.tolist()
    df = ts[ts["anchor_id"].isin(top_ids)].groupby(["anchor_id", "hour"], as_index=False)["pickup_cnt"].mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    for aid in top_ids:
        sub = df[df["anchor_id"] == aid].sort_values("hour")
        ax.plot(sub["hour"], sub["pickup_cnt"], marker="o", linewidth=1.8, label=aid)
    ax.set_title(f"Top {len(top_ids)} 典型 Anchor 日变化曲线")
    ax.set_xlabel("小时")
    ax.set_ylabel("平均订单量")
    ax.set_xticks(np.arange(24))
    ax.legend(ncol=2, fontsize=8)
    savefig(fig, out / "07_typical_anchor_daily_curves.png")


def plot_weekday_weekend(ts: pd.DataFrame, out: Path) -> None:
    # 工作日与周末对比用于展示锚点需求的周内规律；若无 daytype 字段则直接跳过。
    if "daytype" not in ts.columns or ts["daytype"].isna().all():
        return
    comp = ts.groupby(["daytype", "hour"], as_index=False)["pickup_cnt"].sum().pivot(index="hour", columns="daytype", values="pickup_cnt").fillna(0).sort_index()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for col in comp.columns:
        ax.plot(comp.index, comp[col], marker="o", linewidth=2, label=str(col))
    ax.set_title("工作日 / 周末锚点需求对比")
    ax.set_xlabel("小时")
    ax.set_ylabel("订单量")
    ax.set_xticks(np.arange(24))
    ax.legend()
    savefig(fig, out / "08_weekday_weekend_comparison.png")


def plot_stats(stats: pd.DataFrame, out: Path) -> None:
    # 这组三联图主要服务于“锚点构建合理性”说明，展示邻域规模、保留簇数和噪声率。
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].hist(stats["local_points"].dropna(), bins=35, color="#72B7B2", edgecolor="white")
    axes[0].set_title("3×3 邻域订单数分布")
    axes[0].set_xlabel("local_points")
    axes[1].hist(stats["kept_clusters"].dropna(), bins=np.arange(-0.5, stats["kept_clusters"].max() + 1.5, 1), color="#F58518", edgecolor="white")
    axes[1].set_title("保留簇数分布")
    axes[1].set_xlabel("kept_clusters")
    axes[2].hist(stats["noise_frac"].dropna(), bins=30, color="#54A24B", edgecolor="white")
    axes[2].set_title("邻域噪声率分布")
    axes[2].set_xlabel("noise_frac")
    savefig(fig, out / "09_neighborhood_stats.png")







def init_diagram(figsize: tuple[float, float], xlim: tuple[float, float], ylim: tuple[float, float], title: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=18)
    return fig, ax


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    text: str,
    width: float,
    height: float,
    facecolor: str = "white",
    edgecolor: str = "black",
    fontsize: float = 10,
    linewidth: float = 1.25,
    weight: str = "normal",
) -> None:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.035,rounding_size=0.06",
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        linespacing=1.35,
        color="black",
    )


def add_module(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    title: str,
    content: str,
    title_h: float = 0.52,
    content_h: float = 1.25,
    gap: float = 0.18,
    title_fontsize: float = 10.5,
    content_fontsize: float = 9.2,
) -> None:
    add_box(ax, (x, y + content_h + gap), title, width, title_h, fontsize=title_fontsize, weight="bold")
    add_box(ax, (x, y), content, width, content_h, fontsize=content_fontsize)


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str = "black", rad: float = 0.0) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.2,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)


def plot_research_framework(out: Path) -> None:
    fig, ax = init_diagram((16.5, 5.8), (0, 16.5), (0, 5.4), "图 1-1 本文研究总体技术路线图")
    modules = [
        ("多源数据输入", "订单数据\nGPS 轨迹数据\nPOI 数据\nTaxi 低频交通特征\n天气数据"),
        ("数据清洗与表达", "异常值过滤\n时间字段标准化\n四环区域裁剪\n70×70 网格映射"),
        ("上车锚点构建", "局部 DBSCAN\n3×3 邻域\n中心网格归属\n锚点去重"),
        ("锚点特征生成", "动态时序特征\n静态空间画像\n历史需求摘要\n供给侧特征"),
        ("时空预测模型", "TimesNet 时间编码\n锚点相似性图\nGATv2 空间传播\n多任务预测"),
        ("推荐约束与排序", "候选锚点生成\nk 匿名隐私区域\n动态价格估计\n多因素综合评分"),
        ("Top-K 推荐输出", "推荐锚点列表\n距离 / 等待时间\n价格 / 隐私状态\n可解释结果"),
    ]
    width = 1.85
    xs = [0.35 + i * 2.25 for i in range(len(modules))]
    for x, (title, content) in zip(xs, modules):
        add_module(ax, x, 1.72, width, title, content, content_h=1.72, content_fontsize=8.6)
    for x in xs[:-1]:
        add_arrow(ax, (x + width, 2.58), (x + 2.2, 2.58))
    ax.text(8.25, 0.65, "核心逻辑：以锚点为中间表示，将需求预测、出行成本与位置隐私约束统一到推荐链路中", ha="center", fontsize=10.5)
    savefig(fig, out / "00_fig_1_1_research_framework.png")



def plot_multisource_data_pipeline(out: Path) -> None:
    fig, ax = init_diagram((14.5, 7.0), (0, 14.5), (0, 7.0), "图 2-1 多源出行数据处理流程图")

    source_items = [
        ("订单数据", "时间逻辑、坐标、费用、重复记录过滤"),
        ("GPS 轨迹数据", "车辆编号规范化、速度异常过滤、时间聚合"),
        ("POI 数据", "类别归并、研究区域过滤、网格映射"),
        ("Taxi 交通特征", ".dat 解析、小时/日尺度交通背景统计"),
        ("天气数据", "日期标准化、天气类别编码、时间片关联"),
    ]
    y_positions = [5.75, 4.75, 3.75, 2.75, 1.75]
    for (title, content), y in zip(source_items, y_positions):
        add_box(ax, (0.55, y), f"{title}\n{content}", 3.25, 0.62, fontsize=8.6, linewidth=1.1)
        add_arrow(ax, (3.8, y + 0.31), (4.75, 3.75), rad=0.05 if y > 3.75 else -0.05)

    add_box(ax, (4.9, 3.05), "统一空间与时间基准\n北京四环范围 / 70×70 规则网格\n小时与半小时粒度时间片", 2.75, 1.35, fontsize=9.2, linewidth=1.3, weight="bold")

    middle_items = [
        ("锚点基础表", "anchors.csv\nanchor_features.csv", 8.6, 5.15),
        ("锚点时序表", "anchor_ts.csv\n需求、供给、等待状态", 8.6, 3.50),
        ("融合特征表", "语义、交通、天气\n历史需求统计", 8.6, 1.85),
    ]
    for title, content, x, y in middle_items:
        add_box(ax, (x, y), f"{title}\n{content}", 2.45, 0.9, fontsize=8.8, linewidth=1.2)
        add_arrow(ax, (7.65, 3.72), (8.6, y + 0.45), rad=0.08 if y > 3.5 else -0.08)
        add_arrow(ax, (11.05, y + 0.45), (12.0, 3.72), rad=-0.08 if y > 3.5 else 0.08)

    add_box(ax, (12.1, 3.05), "多源时空数据集\n支撑锚点构建、时空预测\n与推荐系统评估", 1.9, 1.35, fontsize=9.0, linewidth=1.3, weight="bold")
    savefig(fig, out / "10_fig_2_1_multisource_data_pipeline.png")

def plot_local_dbscan_pipeline(out: Path) -> None:
    fig, ax = init_diagram((15.8, 6.7), (0, 15.8), (0, 6.4), "图 3-2 基于 3×3 邻域的局部 DBSCAN 锚点生成流程图")
    modules = [
        ("订单上车点", "清洗后\n上车经纬度点"),
        ("网格映射", "映射至\n70×70 网格"),
        ("中心网格遍历", "选择存在订单的\n中心网格"),
        ("邻域提取", "提取 3×3 邻域\n内的订单点"),
        ("局部聚类", "执行 DBSCAN\n识别局部簇"),
        ("归属判定", "判断簇中心是否\n属于中心网格"),
        ("锚点输出", "去重并生成\n上车锚点"),
    ]
    width = 1.65
    xs = [0.35 + i * 2.12 for i in range(len(modules))]
    for x, (title, content) in zip(xs, modules):
        add_module(ax, x, 3.12, width, title, content, title_h=0.46, content_h=0.82, content_fontsize=8.4)
    for x in xs[:-1]:
        add_arrow(ax, (x + width, 3.86), (x + 2.08, 3.86))

    for row in range(3):
        for col in range(3):
            hatch = "///" if row == 1 and col == 1 else None
            ax.add_patch(Rectangle((6.45 + col * 0.36, 1.55 + row * 0.36), 0.32, 0.32, facecolor="white", edgecolor="black", linewidth=1.0, hatch=hatch))
    ax.text(6.98, 1.12, "局部窗口示意：中心网格及其 8 个邻域", ha="center", fontsize=9.2)
    add_arrow(ax, (11.0, 3.05), (11.0, 1.82))
    ax.text(11.0, 1.15, "仅保留簇中心归属当前中心网格的结果，\n减少邻域重叠带来的重复识别。", ha="center", fontsize=9.2)
    savefig(fig, out / "12_fig_3_2_local_dbscan_pipeline.png")





def plot_anchor_timeseries_pipeline(out: Path) -> None:
    fig, ax = init_diagram((16.0, 7.0), (0, 16.0), (0, 7.0), "图 3-4 锚点时序样本构建流程图")

    main_steps = [
        ("订单归属锚点", "将清洗后的订单\n匹配到最近上车锚点", 0.45, 4.65),
        ("时间片划分", "按 30 分钟或小时粒度\n构造时间索引", 3.15, 4.65),
        ("锚点-时间聚合", "按 anchor_id 和时间片\n统计订单与状态", 5.85, 4.65),
        ("标签构建", "生成需求 pickup_cnt\n等待时间 eta\n供给状态 supply", 8.55, 4.65),
        ("完整面板补全", "补全所有锚点\n在所有时间片的记录\n缺失需求置零", 11.25, 4.65),
        ("时序样本输出", "形成 anchor_ts.csv\n作为模型动态输入", 13.95, 4.65),
    ]
    box_w = 1.75
    box_h = 1.05
    for title, content, x, y in main_steps:
        add_box(ax, (x, y), f"{title}\n{content}", box_w, box_h, fontsize=8.2, linewidth=1.15, weight="bold" if title in ["标签构建", "时序样本输出"] else "normal")
    for _title, _content, x, y in main_steps[:-1]:
        add_arrow(ax, (x + box_w, y + box_h / 2), (x + 2.65, y + box_h / 2))

    feature_sources = [
        ("天气特征", "天气类型\n日期与小时", 3.15, 2.15),
        ("交通特征", "Taxi 低频交通\n速度 / 流量背景", 5.85, 2.15),
        ("空间语义特征", "POI 类别结构\n网格位置", 8.55, 2.15),
        ("历史统计特征", "历史需求均值\n峰谷与周期信息", 11.25, 2.15),
    ]
    for title, content, x, y in feature_sources:
        add_box(ax, (x, y), f"{title}\n{content}", box_w, 0.90, fontsize=8.1, linewidth=1.05)
        add_arrow(ax, (x + box_w / 2, y + 0.90), (12.05, 4.65), rad=0.05 if x < 8 else -0.05)

    add_box(ax, (5.15, 0.65), "模型输入窗口构造\n以 lookback 个历史时间片作为输入，预测 horizon 个未来时间片", 5.7, 0.78, fontsize=9.0, linewidth=1.2)
    add_arrow(ax, (14.82, 4.65), (10.85, 1.04), rad=-0.18)
    ax.text(8.0, 6.25, "核心作用：将离散订单与多源环境信息转换为锚点级规则时序样本", ha="center", fontsize=10.2)
    savefig(fig, out / "11_fig_3_4_anchor_timeseries_pipeline.png")

def plot_timesgatv2_architecture(out: Path) -> None:
    fig, ax = init_diagram((18.0, 7.4), (0, 18.0), (0, 7.4), "图 4-1 TimesNet-GATv2 时空预测模型结构图")

    add_box(ax, (0.55, 4.85), "动态时序输入\n历史 L 个时间片\n需求 / 供给 / 等待\n时间 / 天气 / 交通", 2.55, 1.10, fontsize=8.7, linewidth=1.2)
    add_box(ax, (0.55, 1.45), "静态锚点输入\n经纬度 / 网格位置\nPOI 结构\n历史需求摘要", 2.55, 1.10, fontsize=8.7, linewidth=1.2)

    add_box(ax, (3.95, 5.05), "动态特征映射", 1.95, 0.70, fontsize=9.0, linewidth=1.2)
    add_box(ax, (3.95, 1.65), "静态特征映射", 1.95, 0.70, fontsize=9.0, linewidth=1.2)

    add_box(ax, (6.75, 4.65), "TimesNet 时间编码器\nFFT 周期选择\nTimesBlock 多尺度卷积\n输出时间依赖表示", 2.60, 1.35, fontsize=8.6, linewidth=1.3, weight="bold")
    add_box(ax, (6.75, 1.55), "动静态特征融合\n拼接动态表示与静态画像\n线性变换得到融合表示", 2.60, 1.15, fontsize=8.6, linewidth=1.3)

    add_box(ax, (10.25, 3.05), "GATv2 空间传播层\n基于锚点相似性图\n聚合邻近锚点状态", 2.55, 1.35, fontsize=8.8, linewidth=1.3, weight="bold")
    add_box(ax, (13.55, 3.25), "共享隐藏表示", 1.95, 0.85, fontsize=9.4, linewidth=1.2)

    outputs = [
        ("需求预测\ndemand", 16.05, 5.45),
        ("等待时间预测\neta", 16.05, 3.75),
        ("供给状态预测\nsupply", 16.05, 2.05),
    ]
    for text, x, y in outputs:
        add_box(ax, (x, y), text, 1.65, 0.78, fontsize=8.8, linewidth=1.15)

    add_arrow(ax, (3.10, 5.40), (3.95, 5.40))
    add_arrow(ax, (5.90, 5.40), (6.75, 5.35))
    add_arrow(ax, (9.35, 5.28), (10.25, 4.02), rad=-0.06)

    add_arrow(ax, (3.10, 2.00), (3.95, 2.00))
    add_arrow(ax, (5.90, 2.00), (6.75, 2.10))
    add_arrow(ax, (9.35, 2.10), (10.25, 3.48), rad=0.06)

    add_arrow(ax, (12.80, 3.72), (13.55, 3.68))
    add_arrow(ax, (15.50, 3.68), (16.05, 5.84), rad=0.18)
    add_arrow(ax, (15.50, 3.68), (16.05, 4.14), rad=0.03)
    add_arrow(ax, (15.50, 3.68), (16.05, 2.44), rad=-0.14)

    ax.text(9.0, 0.62, "模型目标：同时刻画锚点需求的周期性时间变化和空间关联关系", ha="center", fontsize=10)
    savefig(fig, out / "13_fig_4_1_timesgatv2_architecture.png")



def plot_model_training_prediction_pipeline(out: Path) -> None:
    fig, ax = init_diagram((16.5, 6.8), (0, 16.5), (0, 6.8), "图 4-2 时空预测模型训练与预测流程图")

    steps = [
        ("锚点时序数据", "anchor_ts.csv\n动态特征 + 静态特征", 0.55, 4.55),
        ("滑动窗口构造", "lookback 历史窗口\nhorizon 预测目标", 3.15, 4.55),
        ("数据集划分", "训练集 / 验证集 / 测试集\n按时间顺序划分", 5.75, 4.55),
        ("模型前向传播", "TimesNet 时间编码\nGATv2 空间传播", 8.35, 4.55),
        ("多任务损失", "需求损失 + 等待损失\n+ 供给状态损失", 10.95, 4.55),
        ("参数更新", "反向传播\n验证集早停与模型选择", 13.55, 4.55),
    ]
    box_w = 1.95
    box_h = 1.00
    for title, content, x, y in steps:
        add_box(ax, (x, y), f"{title}\n{content}", box_w, box_h, fontsize=8.3, linewidth=1.15, weight="bold" if title in ["模型前向传播", "多任务损失"] else "normal")
    for _title, _content, x, y in steps[:-1]:
        add_arrow(ax, (x + box_w, y + box_h / 2), (x + 2.55, y + box_h / 2))

    add_box(ax, (4.35, 2.25), "最佳模型保存\nbest_times_gatv2_model.pt", 2.45, 0.85, fontsize=8.8, linewidth=1.2, weight="bold")
    add_box(ax, (7.15, 2.25), "最新锚点状态输入\n最近 lookback 个时间片", 2.45, 0.85, fontsize=8.8, linewidth=1.2)
    add_box(ax, (9.95, 2.25), "未来状态预测\n需求 / 等待 / 供给", 2.45, 0.85, fontsize=8.8, linewidth=1.2, weight="bold")
    add_box(ax, (12.75, 2.25), "推荐系统调用\n作为排序与候选筛选依据", 2.45, 0.85, fontsize=8.8, linewidth=1.2)

    add_arrow(ax, (14.52, 4.55), (5.58, 3.10), rad=0.16)
    add_arrow(ax, (6.80, 2.68), (7.15, 2.68))
    add_arrow(ax, (9.60, 2.68), (9.95, 2.68))
    add_arrow(ax, (12.40, 2.68), (12.75, 2.68))

    ax.text(8.25, 0.85, "训练阶段学习时空规律，预测阶段输出最新锚点需求、等待时间和供给状态，用于后续推荐排序。", ha="center", fontsize=10)
    savefig(fig, out / "14_fig_4_2_model_training_prediction_pipeline.png")


def plot_recommendation_ranking_pipeline(out: Path) -> None:
    fig, ax = init_diagram((16.2, 7.0), (0, 16.2), (0, 7.0), "图 5-3 基于动态价格与多因素融合的推荐排序流程图")

    add_box(ax, (0.65, 4.75), "隐私约束后的\n候选锚点集合", 2.05, 1.05, fontsize=8.8, linewidth=1.2, weight="bold")

    score_items = [
        ("需求预测得分", "demand_pred\n需求越高得分越高", 3.45, 5.35),
        ("供需平衡得分", "demand / supply\n缓解供需错配", 3.45, 4.20),
        ("步行距离得分", "distance_m\n距离越近得分越高", 3.45, 3.05),
        ("等待时间得分", "eta_pred\n等待越短得分越高", 3.45, 1.90),
        ("动态价格得分", "estimated_price\n价格越低得分越高", 3.45, 0.75),
    ]
    for title, content, x, y in score_items:
        add_box(ax, (x, y), f"{title}\n{content}", 2.30, 0.76, fontsize=8.1, linewidth=1.05)
        add_arrow(ax, (2.70, 5.28), (3.45, y + 0.38), rad=0.06 if y > 3 else -0.06)

    add_box(ax, (6.75, 2.80), "指标归一化\n统一不同量纲\n映射到可比较区间", 2.10, 1.05, fontsize=8.8, linewidth=1.2, weight="bold")
    for _title, _content, x, y in score_items:
        add_arrow(ax, (x + 2.30, y + 0.38), (6.75, 3.32), rad=-0.04 if y > 3 else 0.04)

    add_box(ax, (9.75, 2.80), "加权综合评分\nscore = w1·需求 + w2·供需\n+ w3·距离 + w4·等待 + w5·价格", 2.65, 1.05, fontsize=8.4, linewidth=1.2, weight="bold")
    add_box(ax, (13.30, 3.65), "按综合得分排序", 1.95, 0.78, fontsize=8.8, linewidth=1.15)
    add_box(ax, (13.30, 2.25), "输出 Top-K\n推荐上车锚点", 1.95, 0.78, fontsize=8.8, linewidth=1.15, weight="bold")

    add_arrow(ax, (8.85, 3.32), (9.75, 3.32))
    add_arrow(ax, (12.40, 3.32), (13.30, 4.04), rad=-0.08)
    add_arrow(ax, (14.28, 3.65), (14.28, 3.03))

    ax.text(8.1, 6.35, "核心思想：在满足隐私与步行约束的候选集合内，综合考虑需求、供需、距离、等待时间和价格。", ha="center", fontsize=10)
    savefig(fig, out / "17_fig_5_3_recommendation_ranking_pipeline.png")

def plot_recommendation_system_architecture(out: Path) -> None:
    fig, ax = init_diagram((15.5, 6.9), (0, 15.5), (0, 6.9), "图 5-1 上车点推荐系统总体架构图")

    layers = [
        ("数据与模型支撑层", "anchors.csv / anchor_features.csv / 预测模型 / 最新状态预测", 5.25),
        ("候选锚点生成层", "用户当前位置 → 距离计算 → 合并需求、供给、等待时间预测", 4.05),
        ("隐私保护约束层", "动态模糊半径扩展 + k 匿名约束 + 最大步行距离 + fallback 标记", 2.85),
        ("综合排序输出层", "需求 / 供需平衡 / 距离 / 等待时间 / 价格 → 加权评分 → Top-K 推荐", 1.65),
    ]
    label_x = 0.75
    content_x = 3.45
    label_w = 2.15
    content_w = 10.95
    h = 0.72
    for title, content, y in layers:
        add_box(ax, (label_x, y), title, label_w, h, fontsize=9.2, linewidth=1.15, weight="normal")
        add_box(ax, (content_x, y), content, content_w, h, fontsize=8.9, linewidth=1.15)

    center_x = content_x + content_w / 2
    for y in [4.88, 3.68, 2.48]:
        add_arrow(ax, (center_x, y), (center_x, y - 0.36))

    savefig(fig, out / "15_fig_5_1_recommendation_system_architecture.png")

def plot_dynamic_privacy_region(anchors: pd.DataFrame, out: Path, k: int = 6) -> None:
    df = anchors[["anchor_lon", "anchor_lat", "point_count"]].dropna().copy()
    if df.empty:
        return

    lon0 = float(df["anchor_lon"].median())
    lat0 = float(df["anchor_lat"].median())
    x = (df["anchor_lon"] - lon0) * 111_000 * np.cos(np.deg2rad(lat0))
    y = (df["anchor_lat"] - lat0) * 111_000

    center_score = np.hypot(x, y)
    idx = int(center_score.sort_values().index[min(20, len(center_score) - 1)])
    user_x = float(x.loc[idx] + 120)
    user_y = float(y.loc[idx] - 80)
    dist = np.hypot(x - user_x, y - user_y)
    nearest = np.sort(dist.values)

    r0 = max(250.0, float(nearest[min(1, len(nearest) - 1)]) * 1.05)
    r1 = max(r0 + 180.0, float(nearest[min(3, len(nearest) - 1)]) * 1.05)
    r_star = max(r1 + 180.0, float(nearest[min(k - 1, len(nearest) - 1)]) * 1.08)
    r_max = r_star * 1.28

    mask = dist <= r_max * 1.15
    local = df.loc[mask]
    lx = x.loc[mask]
    ly = y.loc[mask]
    local_dist = dist.loc[mask]

    fig, ax = plt.subplots(figsize=(8.8, 8.2))
    sizes = np.sqrt(local["point_count"].clip(lower=1)) * 2.0
    ax.scatter(lx, ly, s=sizes, color="#9ECAE1", alpha=0.65, edgecolors="white", linewidths=0.5, label="周边上车锚点")

    selected = local_dist <= r_star
    ax.scatter(
        lx[selected],
        ly[selected],
        s=sizes[selected] * 1.35,
        color="#F58518",
        alpha=0.92,
        edgecolors="#7F3C00",
        linewidths=0.6,
        label=f"满足 k 匿名的候选锚点（k={k}）",
    )
    ax.scatter([user_x], [user_y], s=180, marker="*", color="#E45756", edgecolors="white", linewidths=0.9, zorder=5, label="用户当前位置")

    circles = [
        (r0, "#4C78A8", "初始模糊半径 r0", "--"),
        (r1, "#54A24B", "扩展半径 r1", "-."),
        (r_star, "#E45756", "满足 k 匿名的最小候选区域 r*", "-"),
        (r_max, "#7F7F7F", "最大可接受步行距离 rmax", ":"),
    ]
    for radius, color, label, style in circles:
        ax.add_patch(Circle((user_x, user_y), radius, fill=False, color=color, linestyle=style, linewidth=2.0, label=label))

    ax.annotate(
        "候选锚点不足 k\n继续扩大半径",
        xy=(user_x + r0 * 0.72, user_y + r0 * 0.7),
        xytext=(user_x + r1 * 0.62, user_y + r1 * 0.95),
        arrowprops={"arrowstyle": "->", "color": "#4C78A8"},
        fontsize=10,
    )
    ax.annotate(
        "达到 k 匿名约束\n在该区域内排序",
        xy=(user_x + r_star * 0.72, user_y - r_star * 0.35),
        xytext=(user_x + r_star * 0.22, user_y - r_star * 0.95),
        arrowprops={"arrowstyle": "->", "color": "#E45756"},
        fontsize=10,
    )

    ax.set_title("动态隐私保护候选区域生成示意图", fontsize=15, fontweight="bold")
    ax.set_xlabel("相对东西向距离（米）")
    ax.set_ylabel("相对南北向距离（米）")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True)
    savefig(fig, out / "16_dynamic_privacy_region.png")


def _method_label(name: str) -> str:
    name = str(name)
    if name.startswith("model"):
        return "本文模型"
    if name.startswith("history_mean"):
        return "历史均值基线"
    if name.startswith("last_value"):
        return "上一时刻基线"
    return name


def load_eval_group(eval_dir: Path, prefix: str) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for k in [3, 5, 10]:
        path = eval_dir / f"{prefix}{k}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["top_k"] = k
        df["method"] = df["name"].map(_method_label)
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_eval_metric_panels(df: pd.DataFrame, out_path: Path, title: str) -> None:
    if df.empty:
        return
    metrics = [
        ("hit_rate_at_k", "Hit Rate@K"),
        ("precision_at_k", "Precision@K"),
        ("recall_at_k", "Recall@K"),
        ("ndcg_at_k", "NDCG@K"),
    ]
    methods = [m for m in ["本文模型", "历史均值基线", "上一时刻基线"] if m in set(df["method"])]
    colors = {"本文模型": "#4C78A8", "历史均值基线": "#F58518", "上一时刻基线": "#54A24B"}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    axes = axes.ravel()
    x = np.arange(len(sorted(df["top_k"].unique())))
    width = 0.22
    topks = sorted(df["top_k"].unique())

    for ax, (metric, ylabel) in zip(axes, metrics):
        for i, method in enumerate(methods):
            sub = df[df["method"] == method].set_index("top_k").reindex(topks)
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, sub[metric].values, width=width, label=method, color=colors.get(method), alpha=0.9)
        ax.set_title(ylabel)
        ax.set_xlabel("K")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in topks])
        ax.set_ylim(0, max(1.0, float(df[metric].max()) * 1.15))
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.07)
    savefig(fig, out_path)


def plot_eval_lift_comparison(df: pd.DataFrame, out_path: Path, title: str, metric: str = "lift_vs_global_mean") -> None:
    if df.empty or metric not in df.columns:
        return
    methods = [m for m in ["本文模型", "历史均值基线", "上一时刻基线"] if m in set(df["method"])]
    colors = {"本文模型": "#4C78A8", "历史均值基线": "#F58518", "上一时刻基线": "#54A24B"}
    topks = sorted(df["top_k"].unique())

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for method in methods:
        sub = df[df["method"] == method].set_index("top_k").reindex(topks)
        ax.plot(topks, sub[metric].values, marker="o", linewidth=2.4, label=method, color=colors.get(method))
    ax.set_title(title)
    ax.set_xlabel("K")
    ax.set_ylabel("Lift")
    ax.set_xticks(topks)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    savefig(fig, out_path)


def plot_local_cost_metrics(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    metrics = [
        ("avg_distance_m", "平均步行距离（米）"),
        ("avg_eta_pred", "平均等待时间预测（分钟）"),
        ("avg_estimated_price", "平均预估价格（元）"),
        ("privacy_k_satisfied_rate", "隐私 k 匿名满足率"),
        ("within_walk_limit_rate", "步行约束满足率"),
    ]
    model_df = df[df["method"] == "本文模型"].set_index("top_k").sort_index()
    if model_df.empty:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4.5))
    topks = model_df.index.tolist()
    for ax, (metric, title) in zip(axes, metrics):
        ax.bar([str(k) for k in topks], model_df[metric].values, color="#4C78A8", alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.grid(axis="y", alpha=0.25)
        if "rate" in metric:
            ax.set_ylim(0, 1.08)
    fig.suptitle("本地推荐约束与成本指标（本文模型）", fontsize=15, fontweight="bold", y=1.05)
    savefig(fig, out_path)


def plot_recommendation_topk_result(rec_csv: Path, out: Path) -> None:
    if not rec_csv.exists():
        return
    df = pd.read_csv(rec_csv)
    if df.empty:
        return
    df = df.sort_values("rank")
    labels = [f"Top {int(r)}\n{aid}" for r, aid in zip(df["rank"], df["anchor_id"])]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    axes = axes.ravel()
    panels = [
        ("score", "综合得分", "#4C78A8"),
        ("distance_m", "用户到锚点距离（米）", "#F58518"),
        ("eta_pred", "等待时间预测（分钟）", "#54A24B"),
        ("estimated_price", "预估价格（元）", "#E45756"),
    ]
    for ax, (col, title, color) in zip(axes, panels):
        if col not in df.columns:
            ax.axis("off")
            continue
        ax.bar(labels, pd.to_numeric(df[col], errors="coerce").fillna(0), color=color, alpha=0.9)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("指定起终点 Top-5 推荐结果指标展示", fontsize=15, fontweight="bold", y=1.04)
    savefig(fig, out / "21_recommend_top5_detail.png")



def save_table_image(df: pd.DataFrame, out_path: Path, title: str, max_font_size: int = 10) -> None:
    if df.empty:
        return
    fig_height = max(2.6, 0.45 * len(df) + 1.35)
    fig_width = max(10.5, 1.35 * len(df.columns))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=14)

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(max_font_size)
    table.scale(1.0, 1.35)

    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.8)
        cell.set_facecolor("white")
        if row == 0:
            cell.set_text_props(color="black", weight="bold")
            cell.set_linewidth(1.1)
    savefig(fig, out_path)


def format_eval_table(df: pd.DataFrame, include_local_cost: bool = False) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    cols = [
        "top_k",
        "method",
        "hit_rate_at_k",
        "precision_at_k",
        "recall_at_k",
        "ndcg_at_k",
        "lift_vs_global_mean",
    ]
    if include_local_cost:
        cols.extend([
            "lift_vs_local_candidate_mean",
            "avg_distance_m",
            "avg_eta_pred",
            "avg_estimated_price",
            "privacy_k_satisfied_rate",
            "within_walk_limit_rate",
        ])
    cols = [c for c in cols if c in df.columns]
    out = df[cols].copy().sort_values(["top_k", "method"])
    rename = {
        "top_k": "K",
        "method": "方法",
        "hit_rate_at_k": "Hit Rate@K",
        "precision_at_k": "Precision@K",
        "recall_at_k": "Recall@K",
        "ndcg_at_k": "NDCG@K",
        "lift_vs_global_mean": "Lift-全局均值",
        "lift_vs_local_candidate_mean": "Lift-本地候选均值",
        "avg_distance_m": "平均距离(m)",
        "avg_eta_pred": "平均等待(min)",
        "avg_estimated_price": "平均价格(元)",
        "privacy_k_satisfied_rate": "隐私满足率",
        "within_walk_limit_rate": "步行约束满足率",
    }
    out = out.rename(columns=rename)
    for col in out.columns:
        if col in ["K", "方法"]:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
    return out


def format_recommendation_table(rec_csv: Path) -> pd.DataFrame:
    if not rec_csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(rec_csv).sort_values("rank")
    cols = [
        "rank",
        "anchor_id",
        "score",
        "demand_pred",
        "supply_pred",
        "eta_pred",
        "distance_m",
        "walk_time_min",
        "privacy_radius_m",
        "privacy_anchor_count",
        "estimated_price",
        "surge_multiplier",
    ]
    cols = [c for c in cols if c in df.columns]
    out = df[cols].copy()
    out = out.rename(
        columns={
            "rank": "排名",
            "anchor_id": "锚点ID",
            "score": "综合得分",
            "demand_pred": "需求预测",
            "supply_pred": "供给预测",
            "eta_pred": "等待预测(min)",
            "distance_m": "距离(m)",
            "walk_time_min": "步行时间(min)",
            "privacy_radius_m": "隐私半径(m)",
            "privacy_anchor_count": "匿名锚点数",
            "estimated_price": "预估价格(元)",
            "surge_multiplier": "调价倍率",
        }
    )
    for col in out.columns:
        if col in ["排名", "锚点ID", "匿名锚点数"]:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return out


def save_recommendation_tables(global_df: pd.DataFrame, local_df: pd.DataFrame, rec_csv: Path, out: Path) -> None:
    table_dir = out / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    global_table = format_eval_table(global_df, include_local_cost=False)
    if not global_table.empty:
        global_table.to_csv(table_dir / "table_global_recommendation_metrics.csv", index=False, encoding="utf-8-sig")
        save_table_image(global_table, out / "23_table_global_recommendation_metrics.png", "全局 Top-K 推荐评估结果汇总表", max_font_size=9)

    local_table = format_eval_table(local_df, include_local_cost=True)
    if not local_table.empty:
        local_table.to_csv(table_dir / "table_local_recommendation_metrics.csv", index=False, encoding="utf-8-sig")
        save_table_image(local_table, out / "24_table_local_recommendation_metrics.png", "本地候选 Top-K 推荐评估结果汇总表", max_font_size=8)

    rec_table = format_recommendation_table(rec_csv)
    if not rec_table.empty:
        rec_table.to_csv(table_dir / "table_recommend_top5_detail.csv", index=False, encoding="utf-8-sig")
        save_table_image(rec_table, out / "25_table_recommend_top5_detail.png", "指定起终点 Top-5 推荐结果明细表", max_font_size=8)

def plot_recommendation_evaluation_figures(root: Path, out: Path) -> None:
    eval_dir = root / "evaluation_results"
    global_df = load_eval_group(eval_dir, "eval_global_top")
    local_df = load_eval_group(eval_dir, "local_pickup_recommendation_eval_top")

    plot_eval_metric_panels(global_df, out / "18_global_recommendation_metrics.png", "全局 Top-K 推荐效果对比")
    plot_eval_lift_comparison(global_df, out / "19_global_lift_comparison.png", "全局 Top-K 推荐 Lift 对比", metric="lift_vs_global_mean")
    plot_eval_metric_panels(local_df, out / "20_local_recommendation_metrics.png", "本地候选 Top-K 推荐效果对比")
    plot_local_cost_metrics(local_df, out / "22_local_cost_privacy_metrics.png")
    rec_csv = root / "processed_data" / "recommend_top5.csv"
    plot_recommendation_topk_result(rec_csv, out)
    save_recommendation_tables(global_df, local_df, rec_csv, out)

def write_summary(anchors: pd.DataFrame, ts: pd.DataFrame, out: Path) -> None:
    # 保存一个简要文本摘要，便于汇报时快速引用统计量。
    lines = [
        "可视化摘要",
        "=" * 24,
        f"anchor 总数: {len(anchors)}",
        f"anchor 总订单量: {int(anchors['point_count'].sum())}",
        f"最大 anchor 规模: {int(anchors['point_count'].max())}",
        f"anchor 规模中位数: {anchors['point_count'].median():.2f}",
    ]
    if not ts.empty:
        peak_hour = ts.groupby("hour")["pickup_cnt"].sum().sort_values(ascending=False).index.tolist()
        if peak_hour:
            lines.append(f"全局高峰小时: {peak_hour[0]}")
    path = out / "visualization_summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"已保存: {path}")


def main() -> None:
    args = parse_args()
    setup_style()
    root = project_root()
    cfg = Config(output_dir=Path(args.output_dir))
    out = root / cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # 统一在主流程加载所有输入，后续每张图只消费各自所需的数据切片。
    anchors = pd.read_csv(root / cfg.anchors_csv)
    orders = load_orders(root / cfg.orders_csv)
    stats = pd.read_csv(root / cfg.stats_csv)
    ts = load_ts(root / cfg.anchor_ts_csv, orders)

    plot_raw_density(orders, out, args.sample_orders)
    plot_anchor_map(anchors, out)
    plot_anchor_size(anchors, out)
    plot_anchor_cumulative_contribution(anchors, out)
    plot_global_hourly_demand(ts, out)
    plot_hour_heatmap(ts, out, args.top_n)
    plot_daily_curves(ts, out, args.curve_top_k)
    plot_weekday_weekend(ts, out)
    plot_stats(stats, out)
    plot_research_framework(out)
    plot_multisource_data_pipeline(out)
    plot_local_dbscan_pipeline(out)
    plot_anchor_timeseries_pipeline(out)
    plot_timesgatv2_architecture(out)
    plot_model_training_prediction_pipeline(out)
    plot_recommendation_system_architecture(out)
    plot_dynamic_privacy_region(anchors, out)
    plot_recommendation_ranking_pipeline(out)
    plot_recommendation_evaluation_figures(root, out)
    write_summary(anchors, ts, out)
    print("全部可视化已生成完成。")


if __name__ == "__main__":
    main()
