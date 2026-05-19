# -*- coding: utf-8 -*-
"""
北京四环地理边界提取 & 70×70 网格生成

流程：
  1. 读取北京行政区划 shp（北京.shp）
  2. 读取北京环路 shp（beijing_ring_road.shp），筛选四环路段
  3. 将四环路段几何合并，取外接矩形作为四环地理边界
  4. 用行政区划 unary_union 对四环边界做空间验证（可选裁剪）
  5. 将四环矩形划分为 70×70 共 4900 个网格
     - grid_x：从左到右（西→东），1~70
     - grid_y：从上到下（北→南），1~70
  6. 保存为 processed_data/beijing_grid_70x70.csv
"""

import os
import geopandas as gpd
import pandas as pd
from shapely.geometry import box   # 导入画矩形的工具，用来框住四环范围

# ─────────────────────────────────────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = r"D:\Catherine\python\GraduactionProject"
ADMIN_SHP   = os.path.join(BASE_DIR, "origin_data", "地学路网", "北京行政区划", "北京.shp")
RING_SHP    = os.path.join(BASE_DIR, "origin_data", "北京", "北京环路", "beijing_ring_road.shp")
OUT_DIR     = os.path.join(BASE_DIR, "processed_data")
OUT_CSV     = os.path.join(OUT_DIR, "beijing_grid_70x70.csv")
GRID_N      = 70

os.makedirs(OUT_DIR, exist_ok=True)


def ensure_wgs84(gdf: gpd.GeoDataFrame, name: str = "") -> gpd.GeoDataFrame:
    """确保 GeoDataFrame 使用 WGS-84 (EPSG:4326)。"""
    if gdf.crs is None:
        print(f"  [{name}] CRS 未定义，强制设置为 EPSG:4326")
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        print(f"  [{name}] CRS={gdf.crs}，转换为 EPSG:4326")
        gdf = gdf.to_crs(epsg=4326)
    else:
        print(f"  [{name}] CRS=EPSG:4326 OK")
    return gdf


def load_admin(path: str) -> gpd.GeoDataFrame:
    """读取北京行政区划，返回整个北京市的合并多边形。"""
    print(f"\n[1/4] 读取北京行政区划：{path}")
    gdf = gpd.read_file(path, encoding="gbk")         # gbk避免中文乱码
    print(f"      共 {len(gdf)} 个区，CRS={gdf.crs}")
    gdf = ensure_wgs84(gdf, "行政区划")
    return gdf


def extract_fourth_ring_bbox(ring_shp: str) -> tuple:
    """
    读取环路 shp，筛选四环路段，返回外接矩形 (minlon, maxlon, minlat, maxlat)。

    筛选策略（按优先级）：
      1. NAME 字段英文名含 '4th Ring'（不区分大小写）
      2. NAME 字段含 '四环'（UTF-8 正确读取时）
      3. 两者都不匹配时，回退到已知近似坐标
    """
    print(f"\n[2/4] 读取北京环路：{ring_shp}")
    # 尝试多种编码读取，确保中文字段可用
    gdf = None
    for enc in ("utf-8", "gbk", "gb2312", "latin-1"):
        try:
            gdf = gpd.read_file(ring_shp, encoding=enc)
            # 简单验证：NAME 列是否有可读汉字
            sample = gdf["NAME"].dropna().astype(str).head(20).str.cat()
            if "四环" in sample or "4th Ring" in sample.lower():
                print(f"      编码 {enc} 读取成功，NAME 字段含目标关键词")
                break
        except Exception:
            continue
    if gdf is None:
        gdf = gpd.read_file(ring_shp)  # 最后回退

    gdf = ensure_wgs84(gdf, "环路")
    print(f"      共 {len(gdf)} 条路段，列：{gdf.columns.tolist()}")

    # ── 筛选四环 ──────────────────────────────────────────────────────────────
    name_col = gdf["NAME"].astype(str)
    mask = (
        name_col.str.contains("4th Ring", case=False, na=False)
        | name_col.str.contains("四环", na=False)
        | name_col.str.contains(r"[东西南北]四环", na=False, regex=True)
    )
    ring4 = gdf[mask].copy()
    print(f"      筛选到四环路段：{len(ring4)} 条")

    if len(ring4) == 0:
        # 回退：已知北京四环近似范围
        print("      未匹配到四环路段，使用标准近似范围")
        minlon, maxlon = 116.2680, 116.5100
        minlat, maxlat = 39.8600, 40.0300
    else:
        # 合并几何，取外接矩形
        union = ring4.geometry.union_all()
        minlon, minlat, maxlon, maxlat = union.bounds

    print(f"      四环外接矩形：")
    print(f"        经度 [{minlon:.6f}, {maxlon:.6f}]")
    print(f"        纬度 [{minlat:.6f}, {maxlat:.6f}]")
    return minlon, maxlon, minlat, maxlat


def clip_bbox_to_admin(
    minlon, maxlon, minlat, maxlat,
    admin_gdf: gpd.GeoDataFrame
) -> tuple:
    """
    将四环外接矩形与北京行政区划求交，确保边界在市域内。
    通常四环已完全在北京市域内，此步骤做双重校验。
    """
    print("\n[3/4] 空间校验：四环矩形 ∩ 北京市域")
    beijing_union = admin_gdf.geometry.union_all()
    ring_box = box(minlon, minlat, maxlon, maxlat)
    intersection = ring_box.intersection(beijing_union)

    if intersection.is_empty:
        print("      警告：交集为空，保持原四环矩形")
        return minlon, maxlon, minlat, maxlat

    # 取交集外接矩形（保持矩形网格规整）
    ixmin, iymin, ixmax, iymax = intersection.bounds
    print(f"      交集外接矩形：")
    print(f"        经度 [{ixmin:.6f}, {ixmax:.6f}]")
    print(f"        纬度 [{iymin:.6f}, {iymax:.6f}]")
    return ixmin, ixmax, iymin, iymax


def generate_grid(
    minlon: float, maxlon: float,
    minlat: float, maxlat: float,
    n: int = GRID_N
) -> pd.DataFrame:
    """
    将矩形区域等分为 n×n 网格。

    grid_x : 列索引 1~n（经度方向，西→东，左→右）
    grid_y : 行索引 1~n（纬度方向，北→南，上→下）
    grid_id: 行优先编号（先 y 后 x），从 1 开始

    每格坐标范围：
      minlon/maxlon 对应 grid_x
      minlat/maxlat 对应 grid_y（y=1 为最北，纬度最大）
    """
    lon_step = (maxlon - minlon) / n
    lat_step = (maxlat - minlat) / n

    records = []
    grid_id = 1
    for gy in range(1, n + 1):          # y：从上到下（北→南）
        # gy=1 → 最北一行，对应纬度最大段
        row_maxlat = round(maxlat - (gy - 1) * lat_step, 8)
        row_minlat = round(maxlat -  gy      * lat_step, 8)
        for gx in range(1, n + 1):      # x：从左到右（西→东）
            col_minlon = round(minlon + (gx - 1) * lon_step, 8)
            col_maxlon = round(minlon +  gx      * lon_step, 8)
            records.append({
                "grid_id": grid_id,
                "grid_x" : gx,
                "grid_y" : gy,
                "minlon" : col_minlon,
                "maxlon" : col_maxlon,
                "minlat" : row_minlat,
                "maxlat" : row_maxlat,
            })
            grid_id += 1

    return pd.DataFrame(records)


def main():
    sep = "═" * 60
    print(sep)
    print("北京四环 70×70 网格生成（基于行政区划 + 环路 shp）")
    print(sep)

    # 1. 行政区划
    admin_gdf = load_admin(ADMIN_SHP)

    # 2. 四环边界矩形
    minlon, maxlon, minlat, maxlat = extract_fourth_ring_bbox(RING_SHP)

    # 3. 空间校验
    minlon, maxlon, minlat, maxlat = clip_bbox_to_admin(
        minlon, maxlon, minlat, maxlat, admin_gdf
    )

    # 4. 生成网格
    print(f"\n[4/4] 生成 {GRID_N}×{GRID_N} = {GRID_N**2} 个网格 …")
    grid_df = generate_grid(minlon, maxlon, minlat, maxlat)
    assert len(grid_df) == GRID_N ** 2, f"网格数量异常：{len(grid_df)}"

    print(f"      网格生成完成，共 {len(grid_df)} 行")
    print("\n      前 5 行预览：")
    print(grid_df.head(5).to_string(index=False))
    print("\n      后 5 行预览：")
    print(grid_df.tail(5).to_string(index=False))

    # 5. 保存
    grid_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n结果已保存至：{OUT_CSV}")
    print(sep)


if __name__ == "__main__":
    main()