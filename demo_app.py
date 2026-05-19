from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from recommendation_system import AnchorDemandRecommender, RecommendationConfig


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PICKUP_LON = 116.397
DEFAULT_PICKUP_LAT = 39.908
DEFAULT_DEST_LON = 116.407
DEFAULT_DEST_LAT = 39.914


@st.cache_resource(show_spinner=False)
def get_recommender(project_root: str) -> AnchorDemandRecommender:
    cfg = RecommendationConfig(project_root=Path(project_root))
    return AnchorDemandRecommender(cfg)


@st.cache_data(show_spinner=False)
def get_prediction_df(project_root: str) -> pd.DataFrame:
    recommender = get_recommender(project_root)
    return recommender.predict_latest_state()


def _optional_destination(use_destination: bool, lon: float, lat: float) -> Optional[Tuple[float, float]]:
    if not use_destination:
        return None
    return float(lon), float(lat)


def _format_result_table(df: pd.DataFrame) -> pd.DataFrame:
    display_cols = {
        "rank": "排名",
        "anchor_id": "上车点ID",
        "distance_m": "距离/m",
        "walk_time_min": "步行/min",
        "demand_pred": "预测需求",
        "supply_pred": "预测供给",
        "surge_multiplier": "动态倍率",
        "eta_pred": "等待/min",
        "estimated_price": "预估价格",
        "score": "综合分",
        "privacy_radius_m": "候选半径/m",
        "within_walk_limit": "步行范围内",
    }
    available_cols = [col for col in display_cols if col in df.columns]
    out = df[available_cols].rename(columns={col: display_cols[col] for col in available_cols}).copy()
    numeric_cols = [
        "距离/m",
        "步行/min",
        "预测需求",
        "预测供给",
        "动态倍率",
        "等待/min",
        "预估价格",
        "综合分",
        "候选半径/m",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(3)
    return out


def _get_overflow_candidates(
    recommender: AnchorDemandRecommender,
    pickup_location: Tuple[float, float],
    destination_location: Optional[Tuple[float, float]],
    prediction_df: pd.DataFrame,
    current_result: pd.DataFrame,
    requested_top_k: int,
    max_walk_radius_m: float,
) -> pd.DataFrame:
    missing_count = max(0, int(requested_top_k) - len(current_result))
    if missing_count == 0:
        return pd.DataFrame()

    original_top_k = recommender.cfg.ranking.top_k
    original_max_walk_radius_m = recommender.cfg.ranking.max_walk_radius_m
    try:
        recommender.cfg.ranking.top_k = max(int(requested_top_k) * 3, int(requested_top_k) + missing_count)
        recommender.cfg.ranking.max_walk_radius_m = max(float(max_walk_radius_m) * 5.0, float(max_walk_radius_m) + 2000.0)
        expanded_result = recommender.recommend(
            pickup_location=pickup_location,
            destination_location=destination_location,
            prediction_df=prediction_df,
        )
    finally:
        recommender.cfg.ranking.top_k = original_top_k
        recommender.cfg.ranking.max_walk_radius_m = original_max_walk_radius_m

    used_anchor_ids = set(current_result["anchor_id"].astype(str)) if not current_result.empty else set()
    overflow = expanded_result[~expanded_result["anchor_id"].astype(str).isin(used_anchor_ids)].copy()
    overflow = overflow[pd.to_numeric(overflow["distance_m"], errors="coerce") > float(max_walk_radius_m)].copy()
    if overflow.empty:
        return overflow

    overflow = overflow.head(missing_count).reset_index(drop=True)
    overflow["rank"] = range(len(current_result) + 1, len(current_result) + len(overflow) + 1)
    overflow["within_walk_limit"] = False
    overflow["excess_walk_distance_m"] = (
        pd.to_numeric(overflow["distance_m"], errors="coerce") - float(max_walk_radius_m)
    ).clip(lower=0.0)
    return overflow


def _build_topk_detail_chart(df: pd.DataFrame) -> alt.Chart:
    chart_cols = ["rank", "anchor_id", "score", "distance_m", "eta_pred", "estimated_price"]
    chart_df = df[chart_cols].copy()
    chart_df["rank_label"] = chart_df["rank"].apply(lambda value: f"Top {int(value)}")
    chart_df["anchor_label"] = chart_df["anchor_id"].astype(str)
    chart_df["recommendation"] = chart_df["rank_label"] + "\n" + chart_df["anchor_label"]
    chart_df["综合分"] = pd.to_numeric(chart_df["score"], errors="coerce").round(3)
    chart_df["用户到锚点距离（米）"] = pd.to_numeric(chart_df["distance_m"], errors="coerce").round(1)
    chart_df["等待时间预测（分钟）"] = pd.to_numeric(chart_df["eta_pred"], errors="coerce").round(3)
    chart_df["预计价格（元）"] = pd.to_numeric(chart_df["estimated_price"], errors="coerce").round(2)

    plot_df = chart_df.melt(
        id_vars=["rank", "recommendation", "rank_label", "anchor_label"],
        value_vars=["综合分", "用户到锚点距离（米）", "等待时间预测（分钟）", "预计价格（元）"],
        var_name="指标",
        value_name="数值",
    )

    base = (
        alt.Chart(plot_df)
        .mark_bar(opacity=0.86, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "recommendation:N",
                sort=alt.SortField("rank", order="ascending"),
                title=None,
                axis=alt.Axis(labelAngle=0, labelFontSize=10),
            ),
            y=alt.Y("数值:Q", title=None),
            color=alt.Color("指标:N", legend=None),
            tooltip=[
                alt.Tooltip("rank_label:N", title="排名"),
                alt.Tooltip("anchor_label:N", title="上车点ID"),
                alt.Tooltip("指标:N", title="指标"),
                alt.Tooltip("数值:Q", title="数值"),
            ],
        )
        .properties(width=360, height=180)
    )

    return (
        base.facet(
            facet=alt.Facet("指标:N", title=None, header=alt.Header(labelFontSize=14, labelFontWeight="bold")),
            columns=2,
        )
        .resolve_scale(y="independent")
        .configure_axis(labelFontSize=10, titleFontSize=11, grid=True)
        .configure_view(strokeWidth=0)
    )


def main() -> None:
    st.set_page_config(page_title="上车点推荐系统", layout="wide")
    st.title("网约车上车点推荐系统")
    st.caption("输入当前位置和可选目的地，生成 Top-K 推荐上车点。")

    with st.sidebar:
        st.header("输入参数")
        pickup_lon = st.number_input("当前位置经度", value=DEFAULT_PICKUP_LON, format="%.6f")
        pickup_lat = st.number_input("当前位置纬度", value=DEFAULT_PICKUP_LAT, format="%.6f")
        use_destination = st.checkbox("输入目的地", value=True)
        dest_lon = st.number_input("目的地经度", value=DEFAULT_DEST_LON, format="%.6f", disabled=not use_destination)
        dest_lat = st.number_input("目的地纬度", value=DEFAULT_DEST_LAT, format="%.6f", disabled=not use_destination)
        top_k = st.slider("推荐数量 Top-K", min_value=1, max_value=10, value=5)
        privacy_k = st.slider("隐私 k-匿名数量", min_value=1, max_value=10, value=3)
        max_walk_radius_m = st.slider("最大步行半径/m", min_value=100, max_value=1500, value=300, step=50)
        run_button = st.button("生成推荐", type="primary")

    recommender = get_recommender(str(PROJECT_ROOT))
    recommender.cfg.ranking.top_k = int(top_k)
    recommender.cfg.ranking.privacy_k = int(privacy_k)
    recommender.cfg.ranking.max_walk_radius_m = float(max_walk_radius_m)

    ckpt_exists = recommender.cfg.model_path.exists()
    st.info(
        "当前使用训练模型预测。" if ckpt_exists else "未检测到模型权重，将使用历史均值和默认等待时间生成兜底推荐。"
    )

    if not run_button:
        return

    destination = _optional_destination(use_destination, dest_lon, dest_lat)
    pickup_location = (float(pickup_lon), float(pickup_lat))
    with st.spinner("正在生成推荐结果..."):
        pred_df = get_prediction_df(str(PROJECT_ROOT))
        result = recommender.recommend(
            pickup_location=pickup_location,
            destination_location=destination,
            prediction_df=pred_df,
        )
        overflow_result = _get_overflow_candidates(
            recommender=recommender,
            pickup_location=pickup_location,
            destination_location=destination,
            prediction_df=pred_df,
            current_result=result,
            requested_top_k=int(top_k),
            max_walk_radius_m=float(max_walk_radius_m),
        )

    if result.empty:
        st.warning("没有生成可用推荐结果，请尝试扩大最大步行半径或更换当前位置。")
        return

    st.subheader("推荐结果")
    st.dataframe(_format_result_table(result), use_container_width=True, hide_index=True)

    if len(result) < int(top_k):
        st.warning(
            f"当前最大步行半径 {float(max_walk_radius_m):.0f}m 内只有 {len(result)} 个可推荐上车点，"
            f"少于请求的 Top-{int(top_k)}。下方展示超出步行距离的补足候选，仅供参考。"
        )

    if not overflow_result.empty:
        st.subheader("超出步行距离的补足候选")
        overflow_display = _format_result_table(overflow_result)
        overflow_display["超出距离/m"] = pd.to_numeric(
            overflow_result["excess_walk_distance_m"], errors="coerce"
        ).round(3)
        st.dataframe(overflow_display, use_container_width=True, hide_index=True)

    chart_result = pd.concat([result, overflow_result], ignore_index=True) if not overflow_result.empty else result

    st.subheader("推荐结果指标可视化")
    st.altair_chart(_build_topk_detail_chart(chart_result), use_container_width=True)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Top-1 上车点", str(result.iloc[0]["anchor_id"]))
    col2.metric("Top-1 距离/m", f"{result.iloc[0]['distance_m']:.1f}")
    col3.metric("Top-1 供给", f"{result.iloc[0]['supply_pred']:.2f}")
    col4.metric("Top-1 动态倍率", f"{result.iloc[0]['surge_multiplier']:.2f}")
    col5.metric("Top-1 预估价格", f"{result.iloc[0]['estimated_price']:.2f}")

    st.success(f"已生成 {len(result)} 条推荐结果。")


if __name__ == "__main__":
    main()
