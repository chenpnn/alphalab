import numpy as np
import pandas as pd
import duckdb
import os
import datetime
from pathlib import Path
from ..calendar.dateutil import TDays
td = TDays()

class WindDB:
    REQUIRED_TABLES = [
        "AShareSWNIndustriesClass",
        "AShareIndustriesCode",
        "AShareST",
        "AShareEODPrices",
        "AShareEODDerivativeIndicator",
        "AShareDescription",
        "AIndexHS300FreeWeight",
        "AIndexEODPrices",
        "AShareValuationIndicator",
    ]

    TABLE_KEYS = {
        "AShareEODPrices": ("TRADE_DT", "S_INFO_WINDCODE"),
        "AShareEODDerivativeIndicator": ("TRADE_DT", "S_INFO_WINDCODE"),
        "AIndexEODPrices": ("TRADE_DT", "S_INFO_WINDCODE"),
        "AShareValuationIndicator": ("TRADE_DT", "S_INFO_WINDCODE"),
    }

    ST_TYPE = {
        "L": "退市整理",
        "P": "PT",
        "Q": "强制终止挂牌风险警示",
        "R": "恢复上市",
        "S": "ST",
        "T": "退市",
        "V": "退市覆核",
        "X": "创业板暂停上市风险警示",
        "Y": "*ST",
        "Z": "暂停上市",
    }

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.td = TDays()
        self._check_db()
        self.universe = self._load_universe()

    def _table_path(self, table_name):
        return self.db_path / f"{table_name}.parquet"

    def _check_db(self):
        """执行初始化检查：存在性、修改时间、格式有效性等"""
        errors, warnings, file_info = [], [], []
        conn = duckdb.connect()

        for table in self.REQUIRED_TABLES:
            file_path = self._table_path(table)

            # 1. 检查文件是否存在
            if not file_path.is_file():
                errors.append(f"文件不存在: {file_path}")
                continue

            # 2. 获取修改时间
            mtime = file_path.stat().st_mtime
            mdate = datetime.datetime.fromtimestamp(mtime).date()
            file_info.append((file_path, mdate, mtime))

            # 3. 检查文件大小（至少 4KB，过滤空/损坏文件）
            if file_path.stat().st_size < 4096:
                warnings.append(f"文件过小（可能为空或损坏）: {file_path}")

            # 4. 验证 Parquet 格式（使用 DuckDB 尝试读取 schema，不加载数据）
            try:
                conn.execute(f"SELECT * FROM read_parquet('{file_path.as_posix()}') LIMIT 0")
            except Exception as e:
                errors.append(f"Parquet 文件无效 (DuckDB 无法读取): {file_path}，错误: {e}")

        conn.close()

        if not file_info:
            errors.append("没有任何有效的文件可检查")

        # 5. 检查所有文件的修改日期是否在同一批次（容差内）
        if len(file_info) > 1:
            dates = [info[1] for info in file_info]
            min_date = min(dates)
            max_date = max(dates)
            if (max_date - min_date).days > 1:
                warnings.append(f"文件最后修改日期跨度超过1天: 最早 {min_date}，最晚 {max_date}")

        if errors:
            raise RuntimeError("数据库初始化检查失败: " + "; ".join(errors))
        if warnings:
            print("警告: " + "; ".join(warnings))
        else:
            print("Wind 数据库连接成功!")

    def _load_universe(self):
        code_col = "S_INFO_WINDCODE"
        list_col = "S_INFO_LISTDATE"

        df = self.read_table(
            table_name="AShareDescription",
            columns=[code_col, list_col],
            where=f"{list_col} IS NOT NULL AND {list_col} <> ''",
        )

        if df.empty: raise ValueError("未能初始化股票全集")

        return df[code_col].dropna().drop_duplicates().sort_values().tolist()

    def _resolve_codes(self, codes=None):
        if codes is None: return self.universe
        requested = [str(c) for c in codes]
        return [c for c in requested if c in self.universe]

    @staticmethod
    def _format_wind_dates(dates):
        if dates is None: return None
        return [pd.to_datetime(d).strftime("%Y%m%d") for d in dates]

    @staticmethod
    def _sql_in(values):
        return ", ".join(f"'{str(x)}'" for x in values)

    @classmethod
    def _table_key_cols(cls, table_name):
        if table_name not in cls.TABLE_KEYS:
            raise ValueError(f"Unsupported table for panel query: {table_name}")
        return cls.TABLE_KEYS[table_name]

    def _trading_days(self, start_date, end_date):
        return pd.DatetimeIndex(self.td.tdays(start_date, end_date, period="D"))

    def read_table(
        self,
        table_name,
        columns="*",
        where=None,
        limit=None,
    ):
        file_path = self._table_path(table_name)
        if not file_path.exists():
            raise FileNotFoundError(f"Parquet 文件不存在: {file_path}")

        if columns != "*" and isinstance(columns, (list, tuple)):
            columns = ", ".join(columns)

        sql = f"SELECT {columns} FROM read_parquet('{file_path.as_posix()}')"
        if where:
            sql += f" WHERE {where}"
        if limit is not None:
            sql += f" LIMIT {limit}"

        conn = duckdb.connect()
        try:
            return conn.execute(sql).df()
        finally:
            conn.close()

    def read_factor_long(
        self,
        table_name: str,
        factor: str,
        dates=None,
        codes=None,
    ):
        date_col, code_col = self._table_key_cols(table_name)
        dates = self._format_wind_dates(dates)
        codes = self._resolve_codes(codes)
        columns = [date_col, code_col, factor]

        where_parts = []
        if dates:
            where_parts.append(f"{date_col} BETWEEN '{min(dates)}' AND '{max(dates)}'")
        if codes:
            where_parts.append(f"{code_col} IN ({self._sql_in(codes)})")

        df = self.read_table(
            table_name=table_name,
            columns=columns,
            where=" AND ".join(where_parts) if where_parts else None,
        )

        if df.empty: 
            return pd.DataFrame(columns=["date", "code", factor])
        if dates: 
            df = df[df[date_col].isin(dates)]

        df[date_col] = pd.to_datetime(df[date_col], format="%Y%m%d", errors="coerce")
        df[code_col] = df[code_col].astype(str)
        df = (
            df.dropna(subset=[date_col, code_col])
            .sort_values([date_col, code_col])
            .reset_index(drop=True)
            .rename(columns={date_col: "date", code_col: "code"})
        )

        return df

    def read_factor_wide(
        self,
        table_name: str,
        factor: str,
        dates=None,
        codes=None,
    ):
        codes = self._resolve_codes(codes)

        df = self.read_factor_long(
            table_name=table_name,
            factor=factor,
            dates=dates,
            codes=codes,
        )

        if df.empty: 
            return pd.DataFrame(columns=codes)

        duplicated = df.duplicated(["date", "code"])
        if duplicated.any():
            raise ValueError(f"duplicated rows found for (date, code), count={duplicated.sum()}")

        wide = df.pivot(index="date", columns="code", values=factor)
        wide = wide.reindex(columns=codes).sort_index()
        wide.index.name = None
        wide.columns.name = None
        return wide

    def read_listed_days_wide(
        self,
        start_date=None,
        end_date=None,
        codes=None,
    ):
        """
        根据 AShareDescription 计算所有 A 股上市天数，返回 date * code 宽表。

        规则
        ----
        - 上市日当天记为 1。
        - 未上市日期为 NaN。
        - 若存在退市日，则退市日之后为 NaN。
        """
        code_col = "S_INFO_WINDCODE"
        list_col = "S_INFO_LISTDATE"
        delist_col = "S_INFO_DELISTDATE"

        codes = self._resolve_codes(codes)
        if not codes:
            return pd.DataFrame()

        df = self.read_table(
            table_name="AShareDescription",
            columns=[code_col, list_col, delist_col],
            where=f"{code_col} IN ({self._sql_in(codes)})",
        )

        if df.empty:
            return pd.DataFrame(columns=codes)

        df[code_col] = df[code_col].astype(str)
        df[list_col] = pd.to_datetime(df[list_col], format="%Y%m%d", errors="coerce")
        df[delist_col] = pd.to_datetime(df[delist_col], format="%Y%m%d", errors="coerce")

        df = (
            df.dropna(subset=[code_col, list_col])
            .drop_duplicates(subset=[code_col], keep="last")
            .set_index(code_col)
        )

        codes = [c for c in codes if c in df.index]
        if not codes:
            return pd.DataFrame()

        start = pd.to_datetime(start_date) if start_date is not None else df.loc[codes, list_col].min()
        end = pd.to_datetime(end_date) if end_date is not None else pd.Timestamp.today().normalize()
        dates = self._trading_days(start, end)

        if dates.empty:
            return pd.DataFrame(index=dates, columns=codes)

        list_dates = df.loc[codes, list_col]
        delist_dates = df.loc[codes, delist_col]

        date_arr = dates.values[:, None]
        list_arr = list_dates.values[None, :]

        listed_days = (date_arr - list_arr).astype("timedelta64[D]").astype(float) + 1.0

        delist_arr = delist_dates.fillna(pd.Timestamp.max).values[None, :]
        valid = (date_arr >= list_arr) & (date_arr <= delist_arr)
        listed_days[~valid] = np.nan

        out = pd.DataFrame(listed_days, index=dates, columns=codes)
        out.index.name = None
        out.columns.name = None
        return out

    def read_st_status_wide(
        self,
        start_date=None,
        end_date=None,
        codes=None,
        *,
        include_restore: bool = True,
        sep: str = ",",
    ) -> pd.DataFrame:
        code_col = "S_INFO_WINDCODE"
        entry_col = "ENTRY_DT"
        remove_col = "REMOVE_DT"
        type_col = "S_TYPE_ST"

        codes = self._resolve_codes(codes)

        start = None if start_date is None else pd.to_datetime(start_date)
        end = None if end_date is None else pd.to_datetime(end_date)

        where_parts = []
        if codes:
            where_parts.append(f"{code_col} IN ({self._sql_in(codes)})")
        if end is not None:
            where_parts.append(f"{entry_col} <= '{end.strftime('%Y%m%d')}'")
        if start is not None:
            start_str = start.strftime("%Y%m%d")
            where_parts.append(
                f"({remove_col} IS NULL OR {remove_col} = '' OR {remove_col} >= '{start_str}' OR {type_col} = 'R')"
            )

        df = self.read_table(
            table_name="AShareST",
            columns=[code_col, entry_col, remove_col, type_col],
            where=" AND ".join(where_parts) if where_parts else None,
        )

        if df.empty:
            if start is None or end is None:
                return pd.DataFrame(columns=codes)
            dates = self._trading_days(start, end)
            return pd.DataFrame(index=dates, columns=codes, dtype=object)

        df[code_col] = df[code_col].astype(str)
        df[type_col] = df[type_col].astype(str)
        df[entry_col] = pd.to_datetime(df[entry_col], format="%Y%m%d", errors="coerce")
        df[remove_col] = pd.to_datetime(df[remove_col], format="%Y%m%d", errors="coerce")

        df = df.dropna(subset=[code_col, entry_col, type_col])
        df = df[df[type_col].isin(self.ST_TYPE)]

        if not include_restore:
            df = df[df[type_col] != "R"]

        if start is None:
            start = df[entry_col].min()
        if end is None:
            end = max(
                df[entry_col].max(),
                df[remove_col].max() if df[remove_col].notna().any() else df[entry_col].max(),
            )

        dates = self._trading_days(start, end)
        if dates.empty:
            return pd.DataFrame(index=dates, columns=codes, dtype=object)

        if df.empty:
            return pd.DataFrame(index=dates, columns=codes, dtype=object)

        frames = []
        for row in df.itertuples(index=False):
            code = getattr(row, code_col)
            entry_dt = getattr(row, entry_col)
            remove_dt = getattr(row, remove_col)
            st_type = getattr(row, type_col)
            status = self.ST_TYPE[st_type]

            if st_type == "R":
                active_dates = dates[dates == entry_dt]
            else:
                active_start = max(entry_dt, dates[0])
                if pd.isna(remove_dt):
                    active_end = dates[-1]
                else:
                    prev_days = dates[dates < remove_dt]
                    if len(prev_days) == 0:
                        continue
                    active_end = prev_days[-1]

                active_dates = dates[(dates >= active_start) & (dates <= active_end)]

            if len(active_dates) == 0:
                continue

            frames.append(pd.DataFrame({"date": active_dates, "code": code, "status": status}))

        if not frames:
            return pd.DataFrame(index=dates, columns=codes, dtype=object)

        long_df = pd.concat(frames, ignore_index=True)
        status_order = {v: i for i, v in enumerate(self.ST_TYPE.values())}

        def join_status(values):
            values = sorted(set(values), key=lambda x: status_order.get(x, 999))
            return sep.join(values)

        wide = (
            long_df.groupby(["date", "code"])["status"]
            .agg(join_status)
            .unstack("code")
            .reindex(index=dates, columns=codes)
        )

        wide.index.name = None
        wide.columns.name = None
        return wide

    def get_sw_industry(self, codes=None, dates=None, level=1) -> pd.DataFrame:
        code_col = "S_INFO_WINDCODE"
        entry_col = "ENTRY_DT"

        if level not in {1, 2, 3}:
            raise ValueError("level must be one of {1, 2, 3}")

        codes = self._resolve_codes(codes)

        ind = pd.read_parquet(self._table_path("AShareSWNIndustriesClass"))
        names = pd.read_parquet(self._table_path("AShareIndustriesCode"))

        ind[entry_col] = pd.to_datetime(ind[entry_col], format="%Y%m%d", errors="coerce")
        ind = ind[ind[code_col].isin(codes)].sort_values([code_col, entry_col])
        names = names[names["LEVELNUM"] == level + 1].copy()

        ind["_join_code"] = ind["SW_IND_CODE"].astype(str).str[: 2 * (level + 1)]
        names["_join_code"] = names["INDUSTRIESCODE"].astype(str).str[: 2 * (level + 1)]

        df = ind.merge(names[["_join_code", "INDUSTRIESNAME"]], on="_join_code", how="left")

        wide = df.pivot_table(
            index=entry_col,
            columns=code_col,
            values="INDUSTRIESNAME",
            aggfunc="last",
        )

        if dates is None:
            start, end = wide.index.min(), wide.index.max()
            dates = self._trading_days(start, end)
        else:
            dates = pd.DatetimeIndex(pd.to_datetime(dates))

        calendar = pd.date_range(
            min(wide.index.min(), dates.min()),
            max(wide.index.max(), dates.max()),
        )

        wide = wide.reindex(calendar).ffill().reindex(dates)
        wide = wide.reindex(columns=codes)
        wide.index.name = None
        wide.columns.name = None
        return wide
