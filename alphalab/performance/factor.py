from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest import run_backtest
from .summary import performance_summary


@dataclass
class FactorEvaluationResult:
    """Outputs from a complete factor evaluation."""

    group_returns: pd.DataFrame
    group_nav: pd.DataFrame
    long_short_returns: pd.Series
    rank_ic: pd.DataFrame
    rank_ic_summary: pd.DataFrame
    turnover: pd.DataFrame
    turnover_summary: pd.Series
    performance: pd.DataFrame


def _normalize_wide_frame(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.astype(str)
    return df


def _check_date_coverage(
    name: str,
    index: pd.Index,
    required_dates: pd.DatetimeIndex,
) -> None:
    data_dates = pd.DatetimeIndex(pd.to_datetime(index))
    missing_dates = required_dates.difference(data_dates)
    if len(missing_dates) > 0:
        preview = [x.strftime("%Y-%m-%d") for x in missing_dates[:5]]
        raise ValueError(f"{name} missing required dates: {preview}")


def calc_future_returns(
    df_open_wide: pd.DataFrame,
    df_close_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Calculate forward-return matrices for factor RankIC analysis."""
    open_price = _normalize_wide_frame(df_open_wide)
    close_price = _normalize_wide_frame(df_close_wide)
    common_cols = open_price.columns.intersection(close_price.columns)
    common_index = open_price.index.intersection(close_price.index)
    open_price = open_price.reindex(index=common_index, columns=common_cols)
    close_price = close_price.reindex(index=common_index, columns=common_cols)

    return {
        "隔夜": open_price.shift(-1) / close_price - 1.0,
        "日内": close_price.shift(-1) / open_price.shift(-1) - 1.0,
        "日间-1D": close_price.shift(-1) / close_price - 1.0,
        "日间-5D": close_price.shift(-5) / close_price - 1.0,
        "日间-20D": close_price.shift(-20) / close_price - 1.0,
    }


def rank_ic_analysis(
    df_fct_wide: pd.DataFrame,
    df_open_wide: pd.DataFrame,
    df_close_wide: pd.DataFrame,
    df_can_trade: pd.DataFrame | None = None,
    *,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    period: str = "D",
    min_samples: int = 30,
) -> pd.DataFrame:
    """Calculate RankIC on calendar-derived rebalance dates."""
    from ..calendar import TDays

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start > end:
        raise ValueError("start_date must be earlier than or equal to end_date")

    fct = _normalize_wide_frame(df_fct_wide)
    open_price = _normalize_wide_frame(df_open_wide)
    close_price = _normalize_wide_frame(df_close_wide)

    dates = TDays().tdays(start, end, period=period)
    dates = pd.DatetimeIndex(dates)
    _check_date_coverage("factor data", fct.index, dates)
    _check_date_coverage("open price data", open_price.index, dates)
    _check_date_coverage("close price data", close_price.index, dates)

    future_returns = calc_future_returns(open_price, close_price)
    can_trade_data = None if df_can_trade is None else _normalize_wide_frame(df_can_trade)

    result = {}  # 隔夜、日内、日间-1D、日间-5D、日间-20D
    for name, ret in future_returns.items():
        common_cols = fct.columns.intersection(ret.columns)
        common_dates = dates.intersection(fct.index).intersection(ret.index)
        if common_dates.empty or common_cols.empty:
            result[name] = pd.Series(dtype=float)
            continue

        x = fct.reindex(index=common_dates, columns=common_cols)
        y = ret.reindex(index=common_dates, columns=common_cols)
        if can_trade_data is None:
            can_trade = pd.DataFrame(True, index=common_dates, columns=common_cols)
        else:
            _check_date_coverage("can_trade data", can_trade_data.index, common_dates)
            can_trade = can_trade_data.reindex(index=common_dates, columns=common_cols).fillna(False)

        valid = x.notna() & y.notna() & can_trade
        valid_count = valid.sum(axis=1)
        rank_ic = x.where(valid).corrwith(y.where(valid), axis=1, method="spearman")
        result[name] = rank_ic.where(valid_count >= min_samples)

    return pd.DataFrame(result).reindex(dates)


def rank_ic_summary(rank_ic: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Summarize RankIC statistics."""
    if isinstance(rank_ic, pd.Series):
        x = rank_ic.dropna()
        std = x.std()
        return pd.Series(
            {
                "RankIC 均值": x.mean(),
                "RankIC 标准差": std,
                "RankICIR": x.mean() / std if std != 0 else np.nan,
                "RankIC 胜率": (x > 0).mean() if not x.empty else np.nan,
                "RankIC T值": x.mean() / (std / np.sqrt(len(x))) if std != 0 else np.nan,
                "RankIC 偏度": x.skew(),
                "RankIC 峰度": x.kurt(),
                "有效期数": len(x),
            }
        )
    return pd.DataFrame({col: rank_ic_summary(rank_ic[col]) for col in rank_ic}).T


def group_portfolio_backtest(
    df_fct_wide: pd.DataFrame,
    df_close_wide: pd.DataFrame,
    df_can_trade: pd.DataFrame | None = None,
    *,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    period: str = "D",
    num_groups: int = 10,
    min_samples: int = 30,
    high_factor_good: bool = True,
    periods_per_year: int = 250,
    cost_rate: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build group target weights and run grouped backtests."""
    from ..calendar import TDays

    if num_groups <= 1:
        raise ValueError("num_groups must be greater than 1")

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start > end:
        raise ValueError("start_date must be earlier than or equal to end_date")

    fct = _normalize_wide_frame(df_fct_wide)
    price = _normalize_wide_frame(df_close_wide).loc[:end]
    td = TDays()
    dates = pd.DatetimeIndex(
        td.tdays(
            start,
            end,
            period=period,
            date_rule="last",
        )
    )
    if dates.empty:
        raise ValueError("calendar rebalance dates are empty")

    trading_dates = pd.DatetimeIndex(td.tdays(start, end, period="D"))
    _check_date_coverage("factor data", fct.index, dates)
    _check_date_coverage("price data", price.index, trading_dates)

    common_cols = price.columns.intersection(fct.columns)
    if common_cols.empty:
        raise ValueError("factor and price data have no common codes")

    fct = fct.reindex(index=dates, columns=common_cols)
    price = price.reindex(columns=common_cols)

    if df_can_trade is None:
        can_trade = pd.DataFrame(True, index=price.index, columns=common_cols)
    else:
        can_trade = _normalize_wide_frame(df_can_trade)
        _check_date_coverage("can_trade data", can_trade.index, dates)
        can_trade = can_trade.reindex(index=price.index, columns=common_cols)
    can_trade = can_trade.fillna(False)
    can_trade_rebal = can_trade.reindex(dates).fillna(False)

    rank = fct.rank(axis=1, method="first", pct=True)
    group_returns = {}
    group_nav = {}
    turnover = {}

    for group in range(1, num_groups + 1):
        lower = (group - 1) / num_groups
        upper = group / num_groups
        selected = (rank > lower) & (rank <= upper) & can_trade_rebal
        selected = selected.where(selected.sum(axis=1) >= min_samples, False)

        target_w = selected.astype(float).div(selected.sum(axis=1), axis=0)
        col = f"G{group}"

        df_wgt = (
            target_w.rename_axis(index="date", columns="code")
            .stack()
            .rename("weight")
            .reset_index()
        )
        df_wgt = df_wgt.loc[df_wgt["weight"] != 0.0]
        if df_wgt.empty:
            raise ValueError(f"{col} cannot form a portfolio with the given min_samples")

        bt_result = run_backtest(
            df_wgt,
            price,
            start_date=dates.min(),
            end_date=end,
            cost_rate=cost_rate,
            normalize=True,
        )
        group_returns[col] = bt_result.returns
        group_nav[col] = bt_result.nav
        turnover[col] = bt_result.turnover

    group_returns = pd.DataFrame(group_returns)
    group_nav = pd.DataFrame(group_nav)
    turnover = pd.DataFrame(turnover)
    if group_returns.empty:
        raise ValueError("no group portfolio can be formed with the given min_samples")
    if group_returns.isna().any().any():
        raise ValueError("group backtest returns contain NaN; check weights or price data")

    top_col = f"G{num_groups}" if high_factor_good else "G1"
    bottom_col = "G1" if high_factor_good else f"G{num_groups}"
    group_returns["LongShort"] = group_returns[top_col] - group_returns[bottom_col]

    group_nav["LongShort"] = (1.0 + group_returns["LongShort"]).cumprod()
    performance = performance_summary(group_returns, periods_per_year=periods_per_year)
    return group_returns, group_nav, turnover, performance


def evaluate_factor(
    df_fct_wide: pd.DataFrame,
    df_open_wide: pd.DataFrame,
    df_close_wide: pd.DataFrame,
    df_can_trade: pd.DataFrame | None = None,
    *,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    period: str = "D",
    num_groups: int = 10,
    min_samples: int = 30,
    high_factor_good: bool = True,
    periods_per_year: int = 250,
    cost_rate: float = 0.0,
) -> FactorEvaluationResult:
    """Run RankIC, grouped backtest, turnover, and performance analysis."""
    group_returns, group_nav, turnover, performance = group_portfolio_backtest(
        df_fct_wide,
        df_close_wide,
        df_can_trade=df_can_trade,
        start_date=start_date,
        end_date=end_date,
        period=period,
        num_groups=num_groups,
        min_samples=min_samples,
        high_factor_good=high_factor_good,
        periods_per_year=periods_per_year,
        cost_rate=cost_rate,
    )
    rank_ic = rank_ic_analysis(
        df_fct_wide,
        df_open_wide,
        df_close_wide,
        df_can_trade=df_can_trade,
        start_date=start_date,
        end_date=end_date,
        period=period,
        min_samples=min_samples,
    )

    return FactorEvaluationResult(
        group_returns=group_returns,
        group_nav=group_nav,
        long_short_returns=group_returns["LongShort"],
        rank_ic=rank_ic,
        rank_ic_summary=rank_ic_summary(rank_ic),
        turnover=turnover,
        turnover_summary=turnover.mean().rename("turnover_mean"),
        performance=performance,
    )
