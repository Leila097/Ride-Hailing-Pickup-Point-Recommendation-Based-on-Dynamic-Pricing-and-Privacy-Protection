import os

import numpy as np
import pandas as pd


def normalize_car_id(value):
    """规范化车牌号，保证带中文前缀的车牌能和 GPS 数据中的车辆 ID 对齐。"""
    if pd.isna(value):
        return None

    text = str(value).strip().upper()
    if not text:
        return None

    if ord(text[0]) > 127:
        text = text[1:]

    return text or None


class GPSDataProcessor:
    """GPS 数据清洗处理器。

    负责按文件批量读取原始 GPS 轨迹数据，完成车辆 ID 规范化、经纬度与速度过滤、
    四环范围裁剪、网格映射、批量去重和结果导出。处理过程采用分批写入，避免一次性加载过多数据。
    """

    def __init__(
        self,
        gps_data_dir,
        output_dir,
        order_data_path,
        batch_size=10,
        max_rows_per_batch=1500000,
    ):
        self.gps_data_dir = gps_data_dir
        self.output_dir = output_dir
        self.order_data_path = order_data_path
        self.batch_size = batch_size
        self.max_rows_per_batch = max_rows_per_batch

        self.column_names = [
            "single_pos_iter",
            "car_id",
            "cur_output_x",
            "cur_output_y",
            "speed",
            "cur_output_time",
            "cur_real_hour",
            "cur_real_minute",
        ]

        self.total_rows = 0
        self.total_cleaned_rows = 0
        self.output_file = os.path.join(self.output_dir, "GPSData_clean.csv")
        self.is_first_batch = True
        self.valid_car_ids = None

        self.ring4_minlon = None
        self.ring4_maxlon = None
        self.ring4_minlat = None
        self.ring4_maxlat = None
        self.lon_breaks = None
        self.lat_breaks = None
        self.grid_n = None
        self.grid_id_lookup = None

    def load_valid_car_ids(self):
        """从清洗后的订单数据中读取有效车辆 ID 集合。

        后续处理 GPS 数据时，只保留在订单表中出现过的车辆，减少无关轨迹点对需求分析的干扰。
        """

        print("正在从订单数据中加载有效车辆 ID...")
        order_df = pd.read_csv(self.order_data_path, usecols=["car_id"])
        normalized_ids = order_df["car_id"].map(normalize_car_id).dropna()
        self.valid_car_ids = set(normalized_ids.unique())
        print(f"已加载 {len(self.valid_car_ids)} 个规范化后的车辆 ID")

    def load_grid(self, grid_csv="processed_data/beijing_grid_70x70.csv"):
        """加载北京四环网格文件，并初始化经纬度边界和网格索引。

        如果网格文件存在，会读取每个网格的经纬度范围，并构建 ``(grid_x, grid_y) -> grid_id`` 的查找表。
        如果网格文件不存在，则使用四环近似边界作为兜底范围，但不做具体网格映射。
        """

        try:
            grid_df = pd.read_csv(grid_csv)
            self.ring4_minlon = grid_df["minlon"].min()
            self.ring4_maxlon = grid_df["maxlon"].max()
            self.ring4_minlat = grid_df["minlat"].min()
            self.ring4_maxlat = grid_df["maxlat"].max()
            self.lon_breaks = np.sort(grid_df["minlon"].unique())
            self.lat_breaks = np.sort(grid_df["maxlat"].unique())[::-1]
            self.grid_n = len(self.lon_breaks)
            self.grid_id_lookup = grid_df.set_index(["grid_x", "grid_y"])["grid_id"]

            print("已加载四环网格边界")
            print(f"  经度范围: [{self.ring4_minlon:.6f}, {self.ring4_maxlon:.6f}]")
            print(f"  纬度范围: [{self.ring4_minlat:.6f}, {self.ring4_maxlat:.6f}]")
            print(f"  网格规模: {self.grid_n}x{self.grid_n} = {self.grid_n ** 2}")
        except FileNotFoundError:
            print(f"警告：未找到网格文件: {grid_csv}")
            print("将使用四环兜底边界，并跳过网格映射。")
            self.ring4_minlon, self.ring4_maxlon = 116.2680, 116.5100
            self.ring4_minlat, self.ring4_maxlat = 39.8600, 40.0300
            self.grid_id_lookup = None

    def _coord_to_grid(self, lon_series: pd.Series, lat_series: pd.Series):
        """把经纬度坐标批量映射到 70x70 网格。

        返回 ``grid_x``、``grid_y`` 和 ``grid_id`` 三组结果，顺序与输入坐标一致。
        该函数依赖 ``load_grid`` 提前初始化好的经纬度分割点和网格 ID 查找表。
        """

        gx = np.searchsorted(self.lon_breaks, lon_series.to_numpy(), side="right")
        gy = np.searchsorted(-self.lat_breaks, -lat_series.to_numpy(), side="right")
        gx = np.clip(gx, 1, self.grid_n).astype("int16", copy=False)
        gy = np.clip(gy, 1, self.grid_n).astype("int16", copy=False)

        grid_pairs = pd.MultiIndex.from_arrays([gx, gy], names=["grid_x", "grid_y"])
        grid_ids = self.grid_id_lookup.reindex(grid_pairs).to_numpy()
        return gx, gy, grid_ids

    def _build_row_filter_mask(self, df: pd.DataFrame) -> pd.Series:
        """生成 GPS 行过滤条件。

        过滤规则包括：车辆必须出现在订单数据中、车辆 ID 和坐标不能为空、经纬度不能为 0、
        坐标必须位于北京附近的粗略范围内、速度必须在合理区间内。如果已加载四环网格，
        还会进一步限制坐标必须落在四环网格边界内。
        """

        mask = (
            (df["car_in_order_data"] == 1)
            & df["car_id"].notna()
            & df["longitude"].notna()
            & df["latitude"].notna()
            & (df["longitude"] != 0)
            & (df["latitude"] != 0)
            & (df["longitude"] >= 115)
            & (df["longitude"] <= 118)
            & (df["latitude"] >= 39)
            & (df["latitude"] <= 41)
            & (df["speed"] >= 0)
            & (df["speed"] < 160)
        )

        if None not in (
            self.ring4_minlon,
            self.ring4_maxlon,
            self.ring4_minlat,
            self.ring4_maxlat,
        ):
            mask &= (
                (df["longitude"] >= self.ring4_minlon)
                & (df["longitude"] <= self.ring4_maxlon)
                & (df["latitude"] >= self.ring4_minlat)
                & (df["latitude"] <= self.ring4_maxlat)
            )

        return mask

    def read_and_process_file(self, file_path, year, month, day):
        """读取单个原始 GPS 文件并完成基础清洗。

        该阶段主要做轻量级预处理：指定列名和数据类型、规范化车辆 ID、重命名经纬度与时间字段、
        标记车辆是否出现在订单数据中、过滤明显无效行，并补充日期、星期、工作日和半小时标记等时间特征。
        批量去重和网格映射会在 ``clean_batch`` 中继续完成。
        """

        df = pd.read_csv(
            file_path,
            header=None,
            names=self.column_names,
            dtype={
                "single_pos_iter": "int32",
                "car_id": "str",
                "cur_output_x": "float32",
                "cur_output_y": "float32",
                "speed": "float32",
                "cur_output_time": "float32",
                "cur_real_hour": "int8",
                "cur_real_minute": "int8",
            },
        )

        original_rows = len(df)

        df["car_id"] = df["car_id"].map(normalize_car_id)
        df = df.rename(
            columns={
                "cur_output_x": "longitude",
                "cur_output_y": "latitude",
                "cur_real_hour": "hour",
                "cur_real_minute": "minute",
            }
        )

        if self.valid_car_ids is not None:
            df["car_in_order_data"] = df["car_id"].isin(self.valid_car_ids).astype("int8")
        else:
            df["car_in_order_data"] = np.int8(0)

        row_mask = self._build_row_filter_mask(df)
        prefilter_removed_rows = int((~row_mask).sum())
        order_outside_rows = int((df["car_in_order_data"] != 1).sum())

        if None not in (
            self.ring4_minlon,
            self.ring4_maxlon,
            self.ring4_minlat,
            self.ring4_maxlat,
        ):
            ring4_outside_rows = int(
                (
                    (df["longitude"] < self.ring4_minlon)
                    | (df["longitude"] > self.ring4_maxlon)
                    | (df["latitude"] < self.ring4_minlat)
                    | (df["latitude"] > self.ring4_maxlat)
                ).sum()
            )
        else:
            ring4_outside_rows = 0

        df = df.loc[row_mask].reset_index(drop=True)
        df.attrs["original_rows"] = original_rows
        df.attrs["prefilter_removed_rows"] = prefilter_removed_rows
        df.attrs["order_outside_rows"] = order_outside_rows
        df.attrs["ring4_outside_rows"] = ring4_outside_rows

        date_text = f"{year}/{month}/{day}"
        date_value = pd.to_datetime(date_text)
        day_of_week = np.int8(date_value.dayofweek)

        df["date"] = date_value
        df["date_time"] = (
            date_text
            + " "
            + df["hour"].astype(str)
            + ":"
            + df["minute"].astype(str).str.zfill(2)
            + ":00"
        )
        df["day_of_week"] = day_of_week
        df["daytype"] = np.int8(day_of_week < 5)
        df["min_half"] = (df["minute"] >= 30).astype("int8")

        column_order = [
            "single_pos_iter",
            "car_id",
            "longitude",
            "latitude",
            "speed",
            "cur_output_time",
            "hour",
            "minute",
            "date",
            "date_time",
            "day_of_week",
            "daytype",
            "min_half",
            "car_in_order_data",
        ]
        return df[column_order]

    def clean_batch(self, batch_df):
        """对一个批次的 GPS 数据做去重和网格映射。

        先按 ``date_time``、``car_id``、``cur_output_time`` 去掉重复定位记录；
        如果已成功加载网格文件，则进一步为每条轨迹点补充 ``grid_id``、``grid_x`` 和 ``grid_y``。
        返回清洗后的数据以及本批次的行数统计信息。
        """

        initial_rows = len(batch_df)

        batch_df = batch_df.drop_duplicates(
            subset=["date_time", "car_id", "cur_output_time"],
            keep="first",
        ).reset_index(drop=True)

        if self.grid_id_lookup is not None and len(batch_df) > 0:
            grid_x, grid_y, grid_id = self._coord_to_grid(
                batch_df["longitude"],
                batch_df["latitude"],
            )
            batch_df["grid_id"] = grid_id
            batch_df["grid_x"] = grid_x
            batch_df["grid_y"] = grid_y

        cleaned_rows = len(batch_df)
        removed_rows = initial_rows - cleaned_rows
        return batch_df, initial_rows, cleaned_rows, removed_rows

    def save_batch(self, batch_df):
        """把清洗后的批次追加写入输出 CSV 文件。"""

        os.makedirs(self.output_dir, exist_ok=True)

        if self.is_first_batch:
            batch_df.to_csv(self.output_file, mode="w", index=False, header=True)
            self.is_first_batch = False
        else:
            batch_df.to_csv(self.output_file, mode="a", index=False, header=False)

    def process_and_save_batch(self, batch_data, batch_count):
        """合并、清洗并保存一个批次的数据。"""

        if not batch_data:
            return

        print(f"\n正在处理批次: {batch_count}")
        batch_df = pd.concat(batch_data, ignore_index=True, copy=False)
        print(f"批次去重前行数: {len(batch_df)}")

        batch_df, initial_rows, cleaned_rows, removed_rows = self.clean_batch(batch_df)

        print(f"批次清洗后行数: {cleaned_rows}")
        print(f"批次去重移除行数: {removed_rows}")

        self.save_batch(batch_df)

        self.total_rows += initial_rows
        self.total_cleaned_rows += cleaned_rows

        print(f"已保存到: {self.output_file}")
        print(
            f"累计输入行数: {self.total_rows}, "
            f"累计清洗后行数: {self.total_cleaned_rows}"
        )

    def process_all_files(self):
        """遍历 GPS 原始数据目录，按批次完成全部文件处理。

        目录名需要是年月格式数字，例如 ``201611``；每个目录下读取 ``.txt`` 文件。
        为控制内存占用，函数会在文件数量达到 ``batch_size`` 或累计行数达到
        ``max_rows_per_batch`` 时触发一次批处理和落盘。
        """

        print("开始处理 GPS 数据...")

        batch_data = []
        batch_rows = 0
        batch_count = 0
        file_count = 0

        for folder in sorted(os.listdir(self.gps_data_dir)):
            folder_path = os.path.join(self.gps_data_dir, folder)
            if not os.path.isdir(folder_path) or not folder.isdigit():
                continue

            year = folder[:4]
            month = folder[4:6]
            print(f"\n正在处理文件夹: {folder}")

            for file in sorted(os.listdir(folder_path)):
                if not file.endswith(".txt"):
                    continue

                file_path = os.path.join(folder_path, file)
                date_str = file.replace("processed_gpsdata_", "").replace(".txt", "")
                day = date_str[2:4]

                df = self.read_and_process_file(file_path, year, month, day)
                file_count += 1

                original_rows = df.attrs.get("original_rows", len(df))
                prefilter_removed_rows = df.attrs.get("prefilter_removed_rows", 0)
                order_outside_rows = df.attrs.get("order_outside_rows", 0)
                ring4_outside_rows = df.attrs.get("ring4_outside_rows", 0)

                print(
                    f"  已读取 {file}: 原始 {original_rows} 行, "
                    f"预过滤移除 {prefilter_removed_rows} 行, 保留 {len(df)} 行"
                )
                print(f"    订单外车辆行数: {order_outside_rows}")
                print(f"    四环外记录行数: {ring4_outside_rows}")

                if df.empty:
                    continue

                batch_data.append(df)
                batch_rows += len(df)

                if len(batch_data) >= self.batch_size or batch_rows >= self.max_rows_per_batch:
                    batch_count += 1
                    self.process_and_save_batch(batch_data, batch_count)
                    batch_data = []
                    batch_rows = 0

        if batch_data:
            batch_count += 1
            self.process_and_save_batch(batch_data, batch_count)

        print("\n" + "=" * 50)
        print("GPS 数据处理完成")
        print(f"处理文件总数: {file_count}")
        print(f"处理批次数: {batch_count}")
        print(f"进入批处理的总行数: {self.total_rows}")
        print(f"最终保存的清洗后行数: {self.total_cleaned_rows}")
        print(f"批清洗阶段移除总行数: {self.total_rows - self.total_cleaned_rows}")
        print("=" * 50)

    def print_summary(self):
        """打印输出文件路径、前 10 行样例和字段类型，便于快速检查清洗结果。"""

        print(f"\n输出文件: {self.output_file}")
        print("\n数据预览:")
        sample_df = pd.read_csv(self.output_file, nrows=10)
        print(sample_df)
        print("\n字段类型:")
        print(sample_df.dtypes)

    def run(self):
        """执行完整 GPS 数据处理流程。"""

        self.load_valid_car_ids()
        self.load_grid()
        self.process_all_files()
        self.print_summary()


if __name__ == "__main__":
    BASE_DIR = r"d:\Catherine\python\GraduactionProject"
    gps_data_dir = os.path.join(BASE_DIR, "origin_data", "GPSData")
    output_dir = os.path.join(BASE_DIR, "clean_data")
    order_data_path = os.path.join(BASE_DIR, "clean_data", "OrderData_clean.csv")
    grid_csv = os.path.join(BASE_DIR, "processed_data", "beijing_grid_70x70.csv")

    processor = GPSDataProcessor(
        gps_data_dir=gps_data_dir,
        output_dir=output_dir,
        order_data_path=order_data_path,
        batch_size=10,
        max_rows_per_batch=1500000,
    )
    processor.load_valid_car_ids()
    processor.load_grid(grid_csv)
    processor.process_all_files()
    processor.print_summary()
