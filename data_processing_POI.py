# -*- coding: utf-8 -*-
"""
POI 数据处理

流程：
  1. 读取北京市POI数据.csv
  2. 四环空间过滤：仅保留经纬度位于四环矩形范围内的记录
     （四环边界来自 data_processing_BJ.py 生成的 beijing_grid_70x70.csv）
  3. Grid 映射：将经纬度映射到 70×70 网格，生成 grid_id / grid_x / grid_y
     （近似规则：np.searchsorted 二分查找 + clip，与 OrderData/GPSData 完全一致）
  4. 保存到 processed_data/POI_clean.csv
"""

import os
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR  = r'D:\Catherine\python\GraduactionProject'
POI_CSV   = os.path.join(BASE_DIR, 'origin_data', 'POI', '北京POI数据', '北京市POI数据.csv')
GRID_CSV  = os.path.join(BASE_DIR, 'processed_data', 'beijing_grid_70x70.csv')
OUT_DIR   = os.path.join(BASE_DIR, 'processed_data')
OUT_CSV   = os.path.join(OUT_DIR, 'POI_clean.csv')

os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: 读取 POI 数据
# ─────────────────────────────────────────────────────────────────────────────
print('Step 1: 读取 POI 数据')

# 尝试多种编码，避免中文乱码
df = None
for enc in ('utf-8', 'utf-8-sig', 'gbk', 'gb2312'):
    try:
        df = pd.read_csv(POI_CSV, encoding=enc)
        print(f'  编码 {enc} 读取成功，共 {len(df)} 行')
        break
    except (UnicodeDecodeError, Exception):
        continue

if df is None:
    raise RuntimeError(f'无法读取 {POI_CSV}，请检查文件编码')

print(f'  原始列名：{df.columns.tolist()}')

# 统一列名（兼容可能的空格或大小写差异）
df.columns = df.columns.str.strip()

# 确认经纬度列存在
assert '经度' in df.columns and '纬度' in df.columns, \
    f'未找到经度/纬度列，当前列名：{df.columns.tolist()}'

initial_rows = len(df)
print(f'  初始行数：{initial_rows}')

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: 基础坐标清洗（北京大范围）
# ─────────────────────────────────────────────────────────────────────────────
print('\nStep 2: 基础坐标清洗（北京范围 115~118°E, 39~41°N）')

df['经度'] = pd.to_numeric(df['经度'], errors='coerce')
df['纬度'] = pd.to_numeric(df['纬度'], errors='coerce')

before = len(df)
df = df[
    df['经度'].notna() & df['纬度'].notna() &
    (df['经度'] != 0) & (df['纬度'] != 0) &
    (df['经度'] >= 115) & (df['经度'] <= 118) &
    (df['纬度'] >= 39)  & (df['纬度'] <= 41)
].copy()
print(f'  移除坐标异常：{before - len(df)} 行，剩余 {len(df)} 行')

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: 加载四环网格文件，提取边界和断点
# ─────────────────────────────────────────────────────────────────────────────
print('\nStep 3: 加载四环网格文件')

try:
    grid_df = pd.read_csv(GRID_CSV)
    RING4_MINLON = grid_df['minlon'].min()
    RING4_MAXLON = grid_df['maxlon'].max()
    RING4_MINLAT = grid_df['minlat'].min()
    RING4_MAXLAT = grid_df['maxlat'].max()
    # 断点数组（与 BJ 脚本 generate_grid 定义完全一致）
    lon_breaks = np.sort(grid_df['minlon'].unique())        # 升序，共 70 个
    lat_breaks = np.sort(grid_df['maxlat'].unique())[::-1]  # 降序，共 70 个（最北在前）
    grid_n     = len(lon_breaks)  # 70
    grid_lookup = grid_df[['grid_id', 'grid_x', 'grid_y']].copy()
    print(f'  四环边界：经度 [{RING4_MINLON:.6f}, {RING4_MAXLON:.6f}]')
    print(f'           纬度 [{RING4_MINLAT:.6f}, {RING4_MAXLAT:.6f}]')
    print(f'  网格规模：{grid_n}x{grid_n} = {grid_n**2} 格')
except FileNotFoundError:
    print(f'  警告：未找到 {GRID_CSV}，使用四环标准近似范围，跳过 Grid 映射')
    RING4_MINLON, RING4_MAXLON = 116.2680, 116.5100
    RING4_MINLAT, RING4_MAXLAT = 39.8600, 40.0300
    grid_df = None
    grid_lookup = None

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: 四环空间过滤
# ─────────────────────────────────────────────────────────────────────────────
print('\nStep 4: 四环空间过滤')

before_ring4 = len(df)
df = df[
    (df['经度'] >= RING4_MINLON) & (df['经度'] <= RING4_MAXLON) &
    (df['纬度'] >= RING4_MINLAT) & (df['纬度'] <= RING4_MAXLAT)
].copy()
print(f'  四环过滤：保留 {len(df)} 行（移除 {before_ring4 - len(df)} 行）')

# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Grid 映射
# 近似规则（与 OrderData / GPSData 完全一致）：
#   - np.searchsorted 在格子断点数组上做二分查找，O(N log G)，G=70
#   - 点落在 [minlon_i, maxlon_i) × [minlat_i, maxlat_i) 的格子内
#   - 恰好落在最大边界的点归入最后一列/行（clip）
#   - 四环过滤后理论上所有点均在范围内，clip 只处理浮点精度边界情况
# ─────────────────────────────────────────────────────────────────────────────
print('\nStep 5: Grid 映射')

if grid_lookup is not None and len(df) > 0:
    gx = np.searchsorted(lon_breaks, df['经度'].values, side='right')
    gy = np.searchsorted(-lat_breaks, -df['纬度'].values, side='right')
    gx = np.clip(gx, 1, grid_n)
    gy = np.clip(gy, 1, grid_n)

    tmp = pd.DataFrame({'grid_x': gx, 'grid_y': gy}, index=df.index)
    tmp = tmp.merge(grid_lookup, on=['grid_x', 'grid_y'], how='left')

    df = df.reset_index(drop=True)
    df['grid_id'] = tmp['grid_id'].values
    df['grid_x']  = tmp['grid_x'].values
    df['grid_y']  = tmp['grid_y'].values

    unmatched = df['grid_id'].isna().sum()
    print(f'  Grid 映射完成（{grid_n}x{grid_n} 网格）')
    print(f'  未匹配到格子的记录：{unmatched} 行（理论应为 0）')
    print(f'  grid_id 范围：[{df["grid_id"].min():.0f}, {df["grid_id"].max():.0f}]')
else:
    print('  跳过 Grid 映射（网格文件未加载）')

# ─────────────────────────────────────────────────────────────────────────────
# Step 6: 保存
# ─────────────────────────────────────────────────────────────────────────────
print('\nStep 6: 保存结果')

df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
print(f'  最终行数：{len(df)}')
print(f'  移除总行数：{initial_rows - len(df)}')
print(f'  结果已保存至：{OUT_CSV}')
print(f'\n  列信息：')
print(df.dtypes)
print('\n  前 5 行预览：')
print(df.head())
