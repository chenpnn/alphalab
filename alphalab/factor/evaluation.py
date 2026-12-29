from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from numbers import Integral
from typing import Literal, Union

import pandas as pd
import polars as pl

Frame = Union[pd.DataFrame, pl.DataFrame]

@dataclass
class RankICResult:
    detail: pl.DataFrame
    summary: pl.DataFrame


def evaluate_rank_ic(
    factor: Frame,
    market: Frame,
    *,
    universe_membership: Frame | None = None,
    forward_fill_membership: bool = False,
    period: Literal["D", "W", "M"] = "D",
    horizons: Sequence[int] = (1,),
    min_obs: int = 30,
    start_date: date | str | None = None,
    end_date: date | str | None = None,
    trading_days: Iterable[date | str] | None = None,
) -> RankICResult:
    """
    计算全市场和可选股票池的截面RankIC。

    factor 包含 date、code、factor；
    market 包含 date、code、adj_close。
    universe_membership 包含 date、code、universe，允许同股同日属于多个池。
    horizons 按 period 计数，例如 period="M" 时 1 表示当月末到下一月末。
    start_date 和 end_date 限定信号日，远期行情可以超出 end_date。
    trading_days 默认取 TDays，自定义日历须覆盖完整周期及未来取价日。
    """
    if period not in {"D", "W", "M"}:
        raise ValueError("period 只能是 D、W 或 M")

    horizons = tuple(horizons)
    if not horizons or any(
        isinstance(h, bool) or not isinstance(h, Integral) or h < 1
        for h in horizons
    ):
        raise ValueError("horizons 必须是非空的正整数序列")
    if isinstance(min_obs, bool) or not isinstance(min_obs, Integral) or min_obs < 2:
        raise ValueError("min_obs 必须是大于等于 2 的整数")

    horizons = sorted({int(h) for h in horizons})
    min_obs = int(min_obs)

    keys = ["date", "code"]
    if isinstance(factor, pd.DataFrame):
        factor = pl.from_pandas(factor[[*keys, "factor"]])
    if isinstance(market, pd.DataFrame):
        market = pl.from_pandas(market[[*keys, "adj_close"]])
    if isinstance(universe_membership, pd.DataFrame):
        universe_membership = pl.from_pandas(
            universe_membership[[*keys, "universe"]]
        )

    value = pl.col("factor").cast(pl.Float64)
    factor = factor.select(
        pl.col("date").cast(pl.Date),
        pl.col("code").cast(pl.String),
        pl.when(value.is_finite()).then(value).alias("factor"),
    )
    price = pl.col("adj_close").cast(pl.Float64)
    market = market.select(
        pl.col("date").cast(pl.Date),
        pl.col("code").cast(pl.String),
        pl.when(price.is_finite() & (price > 0)).then(price).alias("px"),
    )
    for name, table in (("factor", factor), ("market", market)):
        key_table = table.select(keys)
        if any(key_table.null_count().row(0)) or key_table.is_duplicated().any():
            raise ValueError(f"{name} 的 date、code 必须非空且组合唯一")

    if trading_days is None:
        trading_days = market["date"].unique().to_list()

    # 生成给定周期的交易日历
    calendar = (
        pl.DataFrame({"date": list(trading_days)})
        .select(pl.col("date").cast(pl.Date))
        .drop_nulls()
        .unique()
    )
    if calendar.is_empty():
        raise ValueError("交易日历为空")
    if period != "D":
        interval = {"W": "1w", "M": "1mo"}[period]
        calendar = (
            calendar.group_by(pl.col("date").dt.truncate(interval).alias("period"))
            .agg(pl.col("date").max())
            .select("date")
        )
    calendar = calendar.sort("date")

    start = (
        pd.Timestamp(start_date).date()
        if start_date is not None
        else factor["date"].min() or market["date"].min()
    )
    end = (
        pd.Timestamp(end_date).date()
        if end_date is not None
        else factor["date"].max() or market["date"].max()
    )
    if start is not None and end is not None and start > end:
        raise ValueError("start_date 必须早于或等于 end_date")
    eval_dates = (
        calendar.filter(pl.col("date").is_between(start, end))
        if start is not None and end is not None
        else calendar.head(0)
    )

    # 先在完整日历上定位出场日，再按日期和股票代码取价。
    quotes = market.join(calendar, on="date", how="semi")
    panel = quotes.join(eval_dates, on="date", how="semi")
    exit_prices = quotes.rename({"date": "exit_date", "px": "exit_px"})
    return_cols = []

    for h in horizons:
        ret = f"fwdret_{h}"
        exit_dates = calendar.with_columns(
            pl.col("date").shift(-h).alias("exit_date")
        )
        panel = (
            panel.join(exit_dates, on="date", how="left")
            .join(exit_prices, on=["exit_date", "code"], how="left")
            .with_columns((pl.col("exit_px") / pl.col("px") - 1).alias(ret))
            .drop("exit_date", "exit_px")
        )
        return_cols.append(ret)

    panel = panel.join(factor, on=keys, how="left")

    def calc_rank_ic(pool: pl.DataFrame, by: list[str]) -> pl.DataFrame:
        coverage = pool.group_by(by).agg(
            pl.len().alias("universe_size"),
            pl.col("factor").count().alias("factor_count"),
        )
        if by == ["date"]:
            coverage = eval_dates.join(coverage, on="date", how="left").with_columns(
                pl.col("universe_size", "factor_count").fill_null(0)
            )
        coverage = coverage.with_columns(
            pl.when(pl.col("universe_size") > 0)
            .then(pl.col("factor_count") / pl.col("universe_size"))
            .alias("factor_coverage")
        )

        valid_factor = pool.drop_nulls("factor")
        results = []
        for h, ret in zip(horizons, return_cols):
            rank_ic = (
                valid_factor.filter(pl.col(ret).is_finite())
                .group_by(by)
                .agg(
                    pl.len().alias("n_obs"),
                    pl.corr("factor", ret, method="spearman").alias("rank_ic"),
                )
            )
            results.append(
                coverage.join(rank_ic, on=by, how="left").with_columns(
                    pl.lit(h, dtype=pl.Int64).alias("horizon"),
                    pl.col("n_obs").fill_null(0),
                    pl.when(pl.col("n_obs") >= min_obs)
                    .then(pl.col("rank_ic").fill_nan(None))
                    .alias("rank_ic"),
                )
            )
        return pl.concat(results)

    all_market = "全市场"
    detail = (
        calc_rank_ic(panel, ["date"])
        .with_columns(pl.lit(all_market).alias("universe"))
        .select("universe", pl.exclude("universe"))
    )

    if universe_membership is not None:
        membership = (
            universe_membership.select(
                pl.col("date").cast(pl.Date),
                pl.col("code").cast(pl.String),
                pl.col("universe").cast(pl.String),
            )
            .drop_nulls()
            .unique()
        )
        if (membership["universe"] == all_market).any():
            raise ValueError(f"{all_market} 是保留股票池名称")

        if forward_fill_membership:  # 允许向后填充低频的股票池信息
            snapshots = membership.rename({"date": "snapshot_date"})
            snapshot_dates = (
                snapshots.select("universe", "snapshot_date")
                .unique()
                .sort("snapshot_date")
            )

            membership = (
                eval_dates.join(snapshot_dates.select("universe").unique(), how="cross")
                .sort("date")
                .join_asof(
                    snapshot_dates,
                    left_on="date",
                    right_on="snapshot_date",
                    by="universe",
                    strategy="backward",
                    coalesce=False,
                    check_sortedness=False,
                )
                .join(snapshots, on=["universe", "snapshot_date"], how="inner")
                .select("date", "code", "universe")
            )

        # 从成员表出发，缺行情的成员也计入覆盖率分母。
        grouped = (
            membership.join(eval_dates, on="date", how="semi")
            .join(factor, on=keys, how="left")
            .join(panel.select(*keys, *return_cols), on=keys, how="left")
        )
        group_detail = calc_rank_ic(grouped, ["universe", "date"])
        detail = pl.concat([detail, group_detail.select(detail.columns)])

    detail = detail.select(
        "universe",
        "date",
        "horizon",
        "universe_size",
        "factor_count",
        "factor_coverage",
        "n_obs",
        "rank_ic",
    ).sort("universe", "horizon", "date")

    summary = (
        detail.group_by("universe", "horizon")
        .agg(
            pl.col("factor_coverage").mean().alias("mean_factor_coverage"),
            pl.col("rank_ic").count().alias("n_valid_periods"),
            pl.col("rank_ic").gt(0).mean().alias("positive_rank_ic_ratio"),
            pl.col("rank_ic").mean().alias("mean_rank_ic"),
            pl.col("rank_ic").std(ddof=1).alias("rank_ic_std"),
        )
        .with_columns(
            pl.when(pl.col("rank_ic_std") > 0)
            .then(pl.col("mean_rank_ic") / pl.col("rank_ic_std"))
            .alias("rank_ic_ir")
        )
        .sort("universe", "horizon")
        .rename({
            "universe": "股票池",
            "horizon": "预测期限",
            "mean_factor_coverage": "平均覆盖率",
            "n_valid_periods": "有效期数",
            "positive_rank_ic_ratio": "RankIC胜率",
            "mean_rank_ic": "RankIC均值",
            "rank_ic_std": "RankIC标准差",
            "rank_ic_ir": "RankICIR",
        })
    )
    return RankICResult(detail=detail, summary=summary)