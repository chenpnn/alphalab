import pandas as pd
from .result import BacktestResult
from tqdm import tqdm
import warnings

def run_backtest(
    df_wgt: pd.DataFrame,
    df_comp_price: pd.DataFrame,
    *,
    date_col: str = "date",
    code_col: str = "code",
    weight_col: str = "weight",
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    cost_rate: float = 0.0,
    normalize: bool = False,
    show_progress = True,
):
    """
    运行回测并返回结果对象
    """
    if df_wgt.empty:
        raise ValueError("df_wgt is empty.")

    if df_comp_price.empty:
        raise ValueError("df_comp_price is empty.")
    
    required_cols = {date_col, code_col, weight_col}
    missing_cols = required_cols - set(df_wgt.columns)
    if missing_cols:
        raise ValueError(f"df_wgt missing columns: {sorted(missing_cols)}")

    weights_long = df_wgt[[date_col, code_col, weight_col]].copy()
    weights_long[date_col] = pd.to_datetime(weights_long[date_col])
    weights_long[code_col] = weights_long[code_col].astype(str)

    price = df_comp_price.copy()
    price.index = pd.to_datetime(price.index)
    price = price.sort_index()
    price.columns = price.columns.astype(str)

    start_date = weights_long[date_col].min() if start_date is None else pd.to_datetime(start_date)
    end_date = price.index.max() if end_date is None else pd.to_datetime(end_date)

    target_weights = (
        weights_long
        .pivot_table(
            index=date_col,
            columns=code_col,
            values=weight_col,
            aggfunc="sum",
        )
        .sort_index()
        .fillna(0.0)
    ).loc[start_date: end_date]

    common_codes = target_weights.columns.intersection(price.columns)
    missing_codes = target_weights.columns.difference(price.columns)
    if len(missing_codes) > 0:
        warnings.warn(f"Codes in target weights not found in price data: {sorted(missing_codes)}. These codes will be ignored.")

    target_weights = target_weights[common_codes]
    price = price[common_codes]

    if normalize:
        weight_sum = target_weights.abs().sum(axis=1)
        target_weights = target_weights.div(weight_sum.where(weight_sum != 0), axis=0)
        target_weights = target_weights.fillna(0.0)
    
    asset_returns = price.ffill().pct_change(fill_method=None).loc[start_date: end_date].iloc[1:]


    rebal_dates = target_weights.index
    all_dates = asset_returns.index

    invalid_dates = rebal_dates.difference(price.index)
    if len(invalid_dates) > 0:
        raise ValueError(f"调仓日期不在价格数据中: {invalid_dates.tolist()}")

    gross_returns = pd.Series(0.0, index=all_dates, name="gross_returns")
    actual_weights = pd.DataFrame(0.0, index=all_dates, columns=common_codes)

    for i, rebal_date in tqdm(enumerate(rebal_dates), total=len(rebal_dates), desc="回测", disable=not show_progress):
        next_rebal_date = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else end_date

        period_dates = all_dates[(all_dates > rebal_date) & (all_dates <= next_rebal_date)]

        if len(period_dates) == 0:
            continue

        weight = target_weights.loc[rebal_date]
        period_returns = asset_returns.loc[period_dates, common_codes].fillna(0.0)

        # Buy-and-hold portfolio return within the period.
        asset_nav = (1.0 + period_returns).cumprod()
        port_nav = asset_nav.mul(weight, axis=1).sum(axis=1) + 1 - weight.sum()
        gross_returns.loc[period_dates] = pd.Series([1] + port_nav.tolist()).pct_change().dropna().values

        # 每日权重漂移
        drifted_value = asset_nav.mul(weight, axis=1)
        actual_weights.loc[period_dates] = drifted_value.div(
            port_nav.where(port_nav != 0),
            axis=0,
        ).fillna(0.0)
        # total_value = drifted_value.sum(axis=1)
        # actual_weights.loc[period_dates] = drifted_value.div(
        #     total_value.where(total_value != 0),
        #     axis=0,
        # ).fillna(0.0)

    # 换手率
    pre_rebal_weights = actual_weights.reindex(rebal_dates).copy()  # 调仓前实际持仓权重
    pre_rebal_weights.iloc[0] = 0.0  # 首次建仓前为空仓
    turnover = (target_weights - pre_rebal_weights).abs().sum(axis=1)  # 双边换手率

    # 手续费
    costs_on_rebal_dates = turnover * cost_rate
    costs = costs_on_rebal_dates.reindex(all_dates, fill_value=0.0).rename("costs")  # 调仓日当天扣除手续费
    
    initial_cost = costs_on_rebal_dates.get(start_date, 0.0)  # 首次建仓费用
    net_returns = (1 + gross_returns) * (1 - costs) - 1  # 扣费后净收益率

    # 首次建仓费用合并至首个收益交易日
    if len(net_returns) > 0:
        net_returns.iloc[0] = (1 + net_returns.iloc[0]) * (1 - initial_cost) - 1
        costs.iloc[0] = 1 - (1 - costs.iloc[0]) * (1 - initial_cost)

    net_returns.name = "returns"

    nav = (1.0 + net_returns).cumprod()
    nav.name = "nav"

    return BacktestResult(
        returns=net_returns,
        nav=nav,
        weights=actual_weights,
        target_weights=target_weights,
        turnover=turnover,
        costs=costs,
        gross_returns=gross_returns,
    )

