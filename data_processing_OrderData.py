import pandas as pd
import numpy as np

FILE_PATHS = [
    'origin_data/OrderData/201512.csv',
    'origin_data/OrderData/201601.csv',
    'origin_data/OrderData/201602.csv',
]
GRID_CSV = 'processed_data/beijing_grid_70x70.csv'
OUTPUT_PATH = 'clean_data/OrderData_clean.csv'


def load_order_data(file_paths):
    """读取并合并多个订单 CSV 文件。"""
    dfs = []
    for file_path in file_paths:
        try:
            df_temp = pd.read_csv(file_path)
            print(f"读取 {file_path}: {len(df_temp)} 行")
            dfs.append(df_temp)
        except Exception as e:
            print(f"读取 {file_path} 失败: {e}")
    if not dfs:
        raise ValueError('未成功读取任何订单数据文件')
    df = pd.concat(dfs, ignore_index=True)
    print(f"\n合并后总行数: {len(df)} 行\n")
    return df


def convert_time_columns(df):
    """将关键时间字段转换为 datetime 类型。"""
    print("Step 1: 时间格式转换")
    time_columns = [
        'accept_order_time', 'arrive_origin_time',
        'trip_start_time', 'trip_end_time'
    ]
    for col in time_columns:
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except Exception as e:
                print(f" {col} 转换失败: {e}")
        else:
            print(f" {col} 不存在于数据集中")
    return df


def validate_time_logic(df):
    """校验订单时间先后顺序并移除异常记录。"""
    print("\nStep 2: 时间逻辑验证")
    invalid_mask = (
        (df['accept_order_time'] > df['arrive_origin_time']) |
        (df['arrive_origin_time'] > df['trip_start_time']) |
        (df['trip_start_time'] > df['trip_end_time']) |
        df['accept_order_time'].isna() |
        df['arrive_origin_time'].isna() |
        df['trip_start_time'].isna() |
        df['trip_end_time'].isna()
    )
    print(f"时间逻辑异常: {invalid_mask.sum()} 条")
    return df[~invalid_mask].copy()


def validate_coordinates(df, lon_min=115, lon_max=118, lat_min=39, lat_max=41):
    """校验起终点经纬度是否在北京范围内。"""
    print("\nStep 3: 坐标异常值移除")
    missing_coords = [c for c in ['slo', 'sla', 'elo', 'ela'] if c not in df.columns]
    if missing_coords:
        print(f"缺失坐标字段: {missing_coords} 行")

    coord_valid = pd.Series(True, index=df.index)
    if {'slo', 'sla'}.issubset(df.columns):
        invalid_start = (
            df['slo'].isna() | df['sla'].isna() |
            (df['slo'] == 0) | (df['sla'] == 0) |
            (df['slo'] < lon_min) | (df['slo'] > lon_max) |
            (df['sla'] < lat_min) | (df['sla'] > lat_max)
        )
        coord_valid &= ~invalid_start
        print(f"起点经纬度异常: {invalid_start.sum()} 行")
    if {'elo', 'ela'}.issubset(df.columns):
        invalid_end = (
            df['elo'].isna() | df['ela'].isna() |
            (df['elo'] == 0) | (df['ela'] == 0) |
            (df['elo'] < lon_min) | (df['elo'] > lon_max) |
            (df['ela'] < lat_min) | (df['ela'] > lat_max)
        )
        coord_valid &= ~invalid_end
        print(f"终点经纬度异常: {invalid_end.sum()} 行")
    print(f"坐标异常总数: {(~coord_valid).sum()} 行")
    return df[coord_valid].copy()


def recalculate_and_validate_durations(df):
    """重算三个阶段时长并移除负值或缺失记录。"""
    print("\nStep 4: 行程时长验证与重新计算")
    cols = ['accept_order_time', 'arrive_origin_time', 'trip_start_time', 'trip_end_time']
    if all(col in df.columns for col in cols):
        df['searching_minutes'] = (df['arrive_origin_time'] - df['accept_order_time']).dt.total_seconds() / 60
        df['pick_up_minutes'] = (df['trip_start_time'] - df['arrive_origin_time']).dt.total_seconds() / 60
        df['transport_passenger_minutes'] = (df['trip_end_time'] - df['trip_start_time']).dt.total_seconds() / 60
        print("已根据时间戳重新计算时长字段")
        print(f"  searching_minutes 范围: [{df['searching_minutes'].min():.2f}, {df['searching_minutes'].max():.2f}]")
        print(f"  pick_up_minutes 范围: [{df['pick_up_minutes'].min():.2f}, {df['pick_up_minutes'].max():.2f}]")
        print(f"  transport_passenger_minutes 范围: [{df['transport_passenger_minutes'].min():.2f}, {df['transport_passenger_minutes'].max():.2f}]")
    duration_valid = pd.Series(True, index=df.index)
    for field in ['searching_minutes', 'pick_up_minutes', 'transport_passenger_minutes']:
        if field in df.columns:
            invalid = (df[field] < 0) | df[field].isna()
            duration_valid &= ~invalid
            print(f"{field} 异常（负数或缺失）: {invalid.sum()} 行")
    print(f"时长异常总数: {(~duration_valid).sum()} 行")
    return df[duration_valid].copy()


def remove_duplicate_orders(df):
    """按日期、车辆和接单时间去重订单记录。"""
    print("\nStep 5: 重复订单移除")
    duplicate_mask = df.duplicated(subset=['date', 'car_id', 'accept_order_time'], keep='first')
    print(f"重复订单数: {duplicate_mask.sum()} 行")
    return df[~duplicate_mask].copy()


def validate_fares(df, fare_tolerance=0.05):
    """校验价格字段与估价公式的一致性。"""
    print("\nStep 6: 价格异常检测")
    fare_valid = pd.Series(True, index=df.index)
    if 'fare' in df.columns and 'base_fare' in df.columns:
        invalid_fare = (
            (df['fare'] <= 0) | df['fare'].isna() |
            df['base_fare'].isna() | (df['fare'] < df['base_fare'])
        )
        fare_valid &= ~invalid_fare
        print(f"基本价格异常: {invalid_fare.sum()} 行")
        if 'evaluate_dp' in df.columns:
            expected_fare = df['evaluate_dp'] * df['base_fare']
            formula_mismatch = (
                ((df['fare'] - expected_fare).abs() / expected_fare) > fare_tolerance
            ) & (expected_fare > 0)
            fare_valid &= ~formula_mismatch
            print(f"价格公式不匹配: {formula_mismatch.sum()} 行")
    print(f"价格异常总数: {(~fare_valid).sum()} 行")
    return df[fare_valid].copy()


def load_ring4_bounds(grid_csv):
    """从网格文件读取四环边界；若缺失则使用回退范围。"""
    try:
        grid_df = pd.read_csv(grid_csv)
        bounds = {
            'minlon': grid_df['minlon'].min(),
            'maxlon': grid_df['maxlon'].max(),
            'minlat': grid_df['minlat'].min(),
            'maxlat': grid_df['maxlat'].max(),
        }
        print("四环边界（来自网格文件）：")
        print(f"  经度 [{bounds['minlon']:.6f}, {bounds['maxlon']:.6f}]")
        print(f"  纬度 [{bounds['minlat']:.6f}, {bounds['maxlat']:.6f}]")
        return grid_df, bounds
    except FileNotFoundError:
        print(f"警告：未找到 {grid_csv}，使用四环标准近似范围")
        return None, {
            'minlon': 116.2680, 'maxlon': 116.5100,
            'minlat': 39.8600, 'maxlat': 40.0300,
        }


def filter_ring4_orders(df, bounds):
    """仅保留起点和终点都位于四环内的订单。"""
    print("\nStep 7: 四环空间过滤")
    before_ring4 = len(df)
    ring4_mask = (
        (df['slo'] >= bounds['minlon']) & (df['slo'] <= bounds['maxlon']) &
        (df['sla'] >= bounds['minlat']) & (df['sla'] <= bounds['maxlat']) &
        (df['elo'] >= bounds['minlon']) & (df['elo'] <= bounds['maxlon']) &
        (df['ela'] >= bounds['minlat']) & (df['ela'] <= bounds['maxlat'])
    )
    df = df[ring4_mask].copy()
    print(f"四环过滤：保留 {len(df)} 行（移除 {before_ring4 - len(df)} 行）")
    return df


def map_orders_to_grid(df, grid_df, grid_csv=GRID_CSV):
    """将起终点经纬度映射为网格编号与网格坐标。"""
    print("\nStep 8: Grid 映射")
    if grid_df is None:
        try:
            grid_df = pd.read_csv(grid_csv)
        except FileNotFoundError:
            print(f"警告：{grid_csv} 不存在，跳过 Grid 映射")
            return df

    lon_breaks = np.sort(grid_df['minlon'].unique())
    lat_breaks = np.sort(grid_df['maxlat'].unique())[::-1]
    grid_n = len(lon_breaks)

    def coord_to_grid(lon_series, lat_series):
        """使用网格断点将经纬度映射到 grid_x 与 grid_y。"""
        gx = np.searchsorted(lon_breaks, lon_series.values, side='right')
        gy = np.searchsorted(-lat_breaks, -lat_series.values, side='right')
        gx = np.clip(gx, 1, grid_n)
        gy = np.clip(gy, 1, grid_n)
        return pd.Series(gx, index=lon_series.index), pd.Series(gy, index=lon_series.index)

    s_gx, s_gy = coord_to_grid(df['slo'], df['sla'])
    e_gx, e_gy = coord_to_grid(df['elo'], df['ela'])
    grid_lookup = grid_df[['grid_id', 'grid_x', 'grid_y']].copy()

    start_tmp = pd.DataFrame({'grid_x': s_gx.values, 'grid_y': s_gy.values}).merge(
        grid_lookup, on=['grid_x', 'grid_y'], how='left'
    )
    end_tmp = pd.DataFrame({'grid_x': e_gx.values, 'grid_y': e_gy.values}).merge(
        grid_lookup, on=['grid_x', 'grid_y'], how='left'
    )

    old_start_cols, old_end_cols = ['s_id', 's_x', 's_y'], ['e_id', 'e_x', 'e_y']
    cols = df.columns.tolist()
    start_positions = [cols.index(c) for c in old_start_cols if c in cols]
    end_positions = [cols.index(c) for c in old_end_cols if c in cols]
    insert_start = min(start_positions) if start_positions else len(cols)
    insert_end = min(end_positions) if end_positions else len(cols)

    df = df.drop(columns=[c for c in old_start_cols + old_end_cols if c in df.columns])
    insert_start = min(insert_start, len(df.columns))
    insert_end = min(insert_end, len(df.columns))
    if end_positions and start_positions and min(end_positions) > min(start_positions):
        insert_end = max(insert_end - len(old_start_cols), insert_start)

    df.insert(insert_end, 'end_grid_id', end_tmp['grid_id'].values)
    df.insert(insert_end + 1, 'end_grid_x', end_tmp['grid_x'].values)
    df.insert(insert_end + 2, 'end_grid_y', end_tmp['grid_y'].values)
    df.insert(insert_start, 'start_grid_id', start_tmp['grid_id'].values)
    df.insert(insert_start + 1, 'start_grid_x', start_tmp['grid_x'].values)
    df.insert(insert_start + 2, 'start_grid_y', start_tmp['grid_y'].values)

    print(f"Grid 映射完成（{grid_n}x{grid_n} 网格，共 {grid_n ** 2} 格）")
    print(f"  起点未匹配到格子: {start_tmp['grid_id'].isna().sum()} 行")
    print(f"  终点未匹配到格子: {end_tmp['grid_id'].isna().sum()} 行")
    print(f"  start_grid_id 范围: [{start_tmp['grid_id'].min():.0f}, {start_tmp['grid_id'].max():.0f}]")
    print(f"  end_grid_id   范围: [{end_tmp['grid_id'].min():.0f}, {end_tmp['grid_id'].max():.0f}]")
    return df


def validate_spatial_consistency(df):
    """移除起终点同网格但载客时长大于零的可疑订单。"""
    print("\nStep 9: 空间一致性检查")
    spatial_valid = pd.Series(True, index=df.index)
    if {'start_grid_id', 'end_grid_id', 'transport_passenger_minutes'}.issubset(df.columns):
        suspicious = (
            (df['start_grid_id'] == df['end_grid_id']) &
            (df['transport_passenger_minutes'] > 0)
        )
        spatial_valid &= ~suspicious
        print(f"空间不一致记录: {suspicious.sum()} 行")
    print(f"空间异常总数: {(~spatial_valid).sum()} 行")
    return df[spatial_valid].copy()


def cleanup_temp_columns(df):
    """删除清洗过程中产生的临时辅助列。"""
    temp_columns = [
        'time_valid', 'coord_valid', 'duration_valid',
        'fare_valid', 'spatial_valid', 'accept_order_time_sec',
        'trip_end_time_sec', 'total_duration_minutes',
        'total_duration_seconds', 'actual_duration_seconds', 'expected_fare'
    ]
    return df.drop(columns=[c for c in temp_columns if c in df.columns], errors='ignore')


def save_clean_data(df, output_path):
    """将清洗结果保存为 CSV 文件。"""
    df.to_csv(output_path, index=False)
    print(f"\n 清洁数据已保存到: {output_path}")


def main():
    """执行订单数据清洗主流程。"""
    df = load_order_data(FILE_PATHS)
    df = convert_time_columns(df)
    df = validate_time_logic(df)
    df = validate_coordinates(df)
    df = recalculate_and_validate_durations(df)
    df = remove_duplicate_orders(df)
    df = validate_fares(df)
    grid_df, bounds = load_ring4_bounds(GRID_CSV)
    df = filter_ring4_orders(df, bounds)
    df = map_orders_to_grid(df, grid_df)
    df = validate_spatial_consistency(df)
    df = cleanup_temp_columns(df)
    print(f"\n最终清洁数据行数: {len(df)} 行")
    save_clean_data(df, OUTPUT_PATH)


if __name__ == '__main__':
    main()
