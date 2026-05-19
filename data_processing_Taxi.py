# -*- coding: utf-8 -*-
"""
把 Taxi 低频汇总数据转换成 grid 级交通特征。

这个脚本做 4 件事：
1. 扫描 `TaxiSummarizedData` 下的 `.dat` 文件，生成一份特征用途表；
2. 检查 taxi 的 `cell` 与 `beijing_grid_70x70.csv` 的空间范围是否对齐；
3. 将 taxi 的 `cell` 解码成经纬度，再映射到 `grid_id`；
4. 输出：
   - `taxi_traffic_features_daily.csv`
   - `taxi_traffic_features_hourly.csv`

当前采用的工作假设：
- `.dat` 文件中的 key 形如 `(11674, 4015)`；
- 将其解释为放大 100 倍后的经纬度离散格：
  `lon = 11674 / 100 = 116.74`
  `lat = 4015 / 100 = 40.15`
- 再把这个点映射到 `data_processing_BJ.py` 生成的 70×70 网格。
"""

import os, re, pickle
import numpy as np
import pandas as pd

BASE_DIR = r"D:\Catherine\python\GraduactionProject"
TAXI_DIR = os.path.join(BASE_DIR, "origin_data", "taxi", "TaxiSummarizedData")
GRID_CSV = os.path.join(BASE_DIR, "processed_data", "beijing_grid_70x70.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed_data")

# 每个元组依次表示：
# 原始文件前缀、输出特征名、粒度(daily/hourly)、grid内聚合方式、是否推荐、中文说明
FEATURES = [
    ("data_dict_cell_to_avg_speed_of_full_car_in_24_hours", "avg_speed_full_car_daily", "daily", "mean", "yes", "满载车全天平均速度"),
    ("data_dict_cell_to_car_visit_count_in_24_hours", "car_visit_count_daily", "daily", "sum", "yes", "全天车辆访问次数"),
    ("data_dict_cell_to_down_points_count_in_24_hours", "dropoff_count_daily", "daily", "sum", "yes", "全天下车点数量"),
    ("data_dict_cell_to_full_car_line_count_in_24_hours", "full_car_line_count_daily", "daily", "sum", "optional", "满载轨迹线数量"),
    ("data_dict_cell_to_full_car_to_all_cars_line_count_ratio_in_24_hours", "full_car_line_ratio_daily", "daily", "mean", "optional", "满载轨迹线占比"),
    ("data_dict_cell_to_full_car_to_all_cars_ratio_in_24_hours", "full_car_ratio_daily", "daily", "mean", "optional", "满载车占比"),
    ("data_dict_cell_to_full_car_visit_count_in_24_hours", "full_car_visit_count_daily", "daily", "sum", "optional", "满载车访问次数"),
    ("data_dict_cell_to_list_of_avg_speed_of_full_car_in_different_hours", "avg_speed_full_car_hourly", "hourly", "mean", "yes", "分小时满载车平均速度"),
    ("data_dict_cell_to_list_of_car_visit_count_in_different_hours", "car_visit_count_hourly", "hourly", "sum", "yes", "分小时车辆访问次数"),
    ("data_dict_cell_to_list_of_down_points_count_in_different_hours", "dropoff_count_hourly", "hourly", "sum", "yes", "分小时下车点数量"),
    ("data_dict_cell_to_list_of_full_car_line_count_in_different_hours", "full_car_line_count_hourly", "hourly", "sum", "optional", "分小时满载轨迹线数量"),
    ("data_dict_cell_to_list_of_full_car_to_all_cars_line_count_ratio_in_different_hours", "full_car_line_ratio_hourly", "hourly", "mean", "optional", "分小时满载轨迹线占比"),
    ("data_dict_cell_to_list_of_full_car_to_all_cars_ratio_in_different_hours", "full_car_ratio_hourly", "hourly", "mean", "optional", "分小时满载车占比"),
    ("data_dict_cell_to_list_of_full_car_visit_count_in_different_hours", "full_car_visit_count_hourly", "hourly", "sum", "optional", "分小时满载车访问次数"),
    ("data_dict_cell_to_list_of_up_points_count_in_different_hours", "pickup_count_hourly", "hourly", "sum", "yes", "分小时上车点数量"),
    ("data_dict_cell_to_list_of_var_speed_of_full_car_in_different_hours", "var_speed_full_car_hourly", "hourly", "mean", "yes", "分小时速度方差"),
    ("data_dict_cell_to_up_points_count_in_24_hours", "pickup_count_daily", "daily", "sum", "yes", "全天上车点数量"),
    ("data_dict_cell_to_var_car_visit_count_in_24_hours", "var_car_visit_count_daily", "daily", "mean", "optional", "全天车辆访问波动"),
    ("data_dict_cell_to_var_full_car_visit_count_in_24_hours", "var_full_car_visit_count_daily", "daily", "mean", "optional", "全天满载车访问波动"),
    ("data_dict_cell_to_var_speed_of_full_car_in_24_hours", "var_speed_full_car_daily", "daily", "mean", "yes", "全天速度方差"),
]

META = {x[0]: {"feature": x[1], "gran": x[2], "agg": x[3], "rec": x[4], "desc": x[5]} for x in FEATURES}
# 第一版先只处理推荐特征，避免把所有 optional 特征都压进去。
REC_PREFIXES = [x[0] for x in FEATURES if x[4] == "yes"]


def save_feature_catalog():
    """把 FEATURES 保存成说明表，方便你查看每类低频文件有什么含义。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "taxi_feature_catalog.csv")
    pd.DataFrame(
        FEATURES,
        columns=["prefix", "feature_name", "granularity", "aggregation_to_grid", "recommended", "description"]
    ).to_csv(out, index=False, encoding="utf-8-sig")
    return out


class TaxiTrafficFeatureBuilder:
    """完整执行 Taxi 低频特征构建流程。"""

    def __init__(self, taxi_dir, grid_csv, out_dir):
        self.taxi_dir, self.grid_csv, self.out_dir = taxi_dir, grid_csv, out_dir

    def load_grid(self):
        """读取 70×70 网格，并准备后续坐标映射所需的断点和查找表。"""
        g = pd.read_csv(self.grid_csv)
        self.ring4_minlon, self.ring4_maxlon = g["minlon"].min(), g["maxlon"].max()
        self.ring4_minlat, self.ring4_maxlat = g["minlat"].min(), g["maxlat"].max()
        self.lon_breaks = np.sort(g["minlon"].unique())
        self.lat_breaks = np.sort(g["maxlat"].unique())[::-1]
        self.grid_n = len(self.lon_breaks)
        self.grid_lookup = g[["grid_id", "grid_x", "grid_y"]].copy()

    def list_dat_files(self):
        """列出全部 taxi 汇总 `.dat` 文件。"""
        return sorted(f for f in os.listdir(self.taxi_dir) if f.endswith('.dat'))

    def parse_date(self, filename):
        """从文件名里提取日期，例如 `_2015_11_1.dat` -> `2015-11-01`。"""
        y, m, d = map(int, re.search(r"_(\d{4})_(\d{1,2})_(\d{1,2})\.dat$", filename).groups())
        return f"{y:04d}-{m:02d}-{d:02d}"

    def decode_cell(self, key):
        """把 cell key 解码为经纬度点，例如 `(11674,4015)` -> `(116.74,40.15)`。"""
        return key[0] / 100.0, key[1] / 100.0

    def coord_to_grid(self, lon_s, lat_s):
        """把经纬度映射到 `grid_x/grid_y/grid_id`。逻辑与 `data_processing_GPSData.py` 保持一致。"""
        gx = np.clip(np.searchsorted(self.lon_breaks, lon_s.values, side='right'), 1, self.grid_n)
        gy = np.clip(np.searchsorted(-self.lat_breaks, -lat_s.values, side='right'), 1, self.grid_n)
        return pd.DataFrame({'grid_x': gx, 'grid_y': gy}).merge(self.grid_lookup, on=['grid_x', 'grid_y'], how='left')

    def build_alignment_report(self):
        """
        用一个样例文件检查 taxi cell 与当前四环 grid 的重叠程度。

        输出：
        - `taxi_cell_grid_alignment_report.csv`：统计摘要
        - `taxi_cell_grid_alignment_sample.csv`：部分 cell -> grid 映射样例
        """
        name = 'data_dict_cell_to_avg_speed_of_full_car_in_24_hours_2015_11_1.dat'
        data = pickle.load(open(os.path.join(self.taxi_dir, name), 'rb'))
        rows = []
        for k, v in data.items():
            lon, lat = self.decode_cell(k)
            rows.append({'cell_x': k[0], 'cell_y': k[1], 'longitude': lon, 'latitude': lat, 'sample_value': v})
        df = pd.DataFrame(rows)
        df['inside_grid_bbox'] = ((df['longitude'] >= self.ring4_minlon) & (df['longitude'] <= self.ring4_maxlon) & (df['latitude'] >= self.ring4_minlat) & (df['latitude'] <= self.ring4_maxlat))
        inside = df[df['inside_grid_bbox']].copy()
        if not inside.empty:
            grid = self.coord_to_grid(inside['longitude'], inside['latitude'])
            inside = inside.reset_index(drop=True)
            inside[['grid_id', 'grid_x', 'grid_y']] = grid[['grid_id', 'grid_x', 'grid_y']]
        os.makedirs(self.out_dir, exist_ok=True)
        inside.head(200).to_csv(os.path.join(self.out_dir, 'taxi_cell_grid_alignment_sample.csv'), index=False, encoding='utf-8-sig')
        report = pd.DataFrame([{
            'sample_file': name,
            'sample_cell_count': len(df),
            'sample_inside_grid_bbox_count': int(df['inside_grid_bbox'].sum()),
            'sample_inside_grid_bbox_ratio': float(df['inside_grid_bbox'].mean()),
            'cell_lon_min': df['longitude'].min(), 'cell_lon_max': df['longitude'].max(),
            'cell_lat_min': df['latitude'].min(), 'cell_lat_max': df['latitude'].max(),
            'grid_lon_min': self.ring4_minlon, 'grid_lon_max': self.ring4_maxlon,
            'grid_lat_min': self.ring4_minlat, 'grid_lat_max': self.ring4_maxlat,
        }])
        path = os.path.join(self.out_dir, 'taxi_cell_grid_alignment_report.csv')
        report.to_csv(path, index=False, encoding='utf-8-sig')
        return path, report

    def build_rows(self, filename, prefix):
        """
        把单个 `.dat` 文件展开成明细表。

        - daily 文件：每个 cell 只产生 1 行
        - hourly 文件：每个 cell 会展开成 24 个小时行

        同时只保留落在当前四环 grid 范围内的 cell。
        """
        meta = META[prefix]
        data = pickle.load(open(os.path.join(self.taxi_dir, filename), 'rb'))
        rows, date_str = [], self.parse_date(filename)
        for k, raw in data.items():
            lon, lat = self.decode_cell(k)
            if not (self.ring4_minlon <= lon <= self.ring4_maxlon and self.ring4_minlat <= lat <= self.ring4_maxlat):
                continue
            if meta['gran'] == 'daily':
                rows.append({'date': date_str, 'longitude': lon, 'latitude': lat, 'value': np.nan if raw == -1 else raw})
            elif isinstance(raw, (list, tuple)):
                for hour, val in enumerate(raw):
                    rows.append({'date': date_str, 'hour': hour, 'longitude': lon, 'latitude': lat, 'value': np.nan if val == -1 else val})
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        grid = self.coord_to_grid(df['longitude'], df['latitude'])
        df = df.reset_index(drop=True)
        df[['grid_id', 'grid_x', 'grid_y']] = grid[['grid_id', 'grid_x', 'grid_y']]
        return df

    def aggregate_feature(self, df, prefix):
        """
        把同一 `grid_id` 下的多个 taxi cell 聚合成一个 grid 特征值。

        - count 类特征用 `sum`
        - speed / ratio / variance 类特征用 `mean`
        """
        meta = META[prefix]
        keys = ['date', 'grid_id', 'grid_x', 'grid_y'] if meta['gran'] == 'daily' else ['date', 'hour', 'grid_id', 'grid_x', 'grid_y']
        fun = 'sum' if meta['agg'] == 'sum' else 'mean'
        out = getattr(df.groupby(keys, as_index=False)['value'], fun)()
        return out.rename(columns={'value': meta['feature']})

    def merge_tables(self, tables, gran):
        """把多个特征横向拼接成最终的 daily 或 hourly 特征表。"""
        if not tables:
            return pd.DataFrame()
        keys = ['date', 'grid_id', 'grid_x', 'grid_y'] if gran == 'daily' else ['date', 'hour', 'grid_id', 'grid_x', 'grid_y']
        merged = tables[0]
        for t in tables[1:]:
            merged = merged.merge(t, on=keys, how='outer')
        return merged.sort_values(keys).reset_index(drop=True)

    def build_feature_tables(self, prefixes):
        """遍历推荐特征，把 30 天文件逐个展开、聚合，再合并成总表。"""
        files, daily, hourly = self.list_dat_files(), [], []
        for prefix in prefixes:
            parts, meta = [], META[prefix]
            matched = [f for f in files if f.startswith(prefix + '_')]
            for f in matched:
                df = self.build_rows(f, prefix)
                if not df.empty:
                    parts.append(self.aggregate_feature(df, prefix))
            if parts:
                (daily if meta['gran'] == 'daily' else hourly).append(pd.concat(parts, ignore_index=True))
        return self.merge_tables(daily, 'daily'), self.merge_tables(hourly, 'hourly')

    def save_feature_tables(self, daily_df, hourly_df):
        """保存最终结果。"""
        if not daily_df.empty:
            daily_df.to_csv(os.path.join(self.out_dir, 'taxi_traffic_features_daily.csv'), index=False, encoding='utf-8-sig')
        if not hourly_df.empty:
            hourly_df.to_csv(os.path.join(self.out_dir, 'taxi_traffic_features_hourly.csv'), index=False, encoding='utf-8-sig')

    def run(self):
        """完整运行入口。"""
        self.load_grid()
        print('用途表:', save_feature_catalog())
        p, report = self.build_alignment_report()
        print('对齐报告:', p)
        print(report.to_string(index=False))
        daily_df, hourly_df = self.build_feature_tables(REC_PREFIXES)
        self.save_feature_tables(daily_df, hourly_df)
        print('daily shape:', daily_df.shape if not daily_df.empty else (0, 0))
        print('hourly shape:', hourly_df.shape if not hourly_df.empty else (0, 0))


if __name__ == '__main__':
    TaxiTrafficFeatureBuilder(TAXI_DIR, GRID_CSV, OUT_DIR).run()
