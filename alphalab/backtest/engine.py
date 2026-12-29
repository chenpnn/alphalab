from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from math import isfinite, sqrt
from operator import itemgetter
from bisect import bisect_left
from tqdm import tqdm

import polars as pl

#%% 工具函数
def as_polars(table):
    """统一输入。Pandas DataFrame 只在这里转换一次。"""
    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pl.LazyFrame):
        return table.collect()
    return pl.from_pandas(table, include_index=False)


def keyed_table(table, *columns):
    """取出主键和指定字段，并验证 date + code 唯一"""
    table = as_polars(table).select(
        pl.col("date").cast(pl.Date),
        pl.col("code").cast(pl.String),
        *columns,
    )
    if table.select((pl.col("date").is_null() | pl.col("code").is_null()).any()).item():
        raise ValueError("date 和 code 必须有值")

    if table.select(pl.struct("date", "code").is_duplicated().any()).item():
        raise ValueError("同一 date + code 只能出现一次")

    return table


def weight_table(table):
    """
    标准化多头目标权重。

    每个日期是一张完整的目标权重快照。
    权重必须非负, 且单日目标权重合计不能超过1; 未分配的权重保留为现金。
    """
    weights = keyed_table(table, pl.col("weight").cast(pl.Float64))
    if weights.is_empty(): raise ValueError("权重表为空")

    # 检查个股权重
    weight = pl.col("weight")
    valid = (weight.is_finite() & (weight >= 0)).fill_null(False)
    if not weights.select(valid.all()).item():
        raise ValueError("weight 必须是非负的有限数值")

    # 检查单日目标权重合计
    totals = weights.group_by("date").agg(pl.col("weight").sum())
    bad = totals.filter(pl.col("weight") > 1.0 + 1e-8).sort("date")
    if not bad.is_empty():
        day, total = bad.row(0)
        raise ValueError(f"{day} 目标权重合计为 {total:.10f}，不能超过 1")

    return weights.sort("date", "code")


def positive(expr):
    """价格和市值应当是有限正数"""
    return (expr.is_finite() & (expr > 0)).fill_null(False)

def clean_price(expr):
    """把无效价格统一转换为 null。"""
    return pl.when(positive(expr)).then(expr).otherwise(None)


@dataclass(frozen=True)  #实例创建后字段只读
class Quote:
    """
    股票当日的成交参考价、日终估值价和买卖权限
        fill_price: 成交参考价
        mark_price: 日终估值价
        can_buy: 买入权限
        can_sell: 卖出权限
    """
    fill_price: float | None
    mark_price: float | None
    can_buy: bool
    can_sell: bool


@dataclass
class WindBacktestResult:
    daily: pl.DataFrame
    trades: pl.DataFrame
    metrics: dict

#%%

def performance_metrics(daily):
    nav = daily["nav"]
    returns = daily["daily_return"]
    wealth = pl.Series([1.0, *nav.to_list()])
    drawdown = wealth / wealth.cum_max() - 1
    daily_vol = returns.std()

    tol_ret = nav[-1] - 1
    ann_ret = nav[-1] ** (250 / daily.height) - 1
    ann_vol = daily_vol * sqrt(250) if daily_vol is not None else None

    return {
        "total_return": tol_ret,
        "annualized_return": ann_ret,
        "annualized_volatility": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol else None,
        "max_drawdown": drawdown.min(),
        "avg_daily_turnover": daily["turnover"].mean(),
        "total_cost": daily["cost"].sum(),
    }


#%%
class PortfolioBook:
    """维护单个多头组合: 初始现金为 1, 持仓按复权份额记账"""

    def __init__(self, schedule, record_trades, buy_rate=0, sell_rate=0):
        # 调仓计划按成交日升序提供 (成交日, {股票代码: 目标权重})
        self.schedule = iter(schedule)
        self.pending = next(self.schedule, None)
        self.buy_rate = buy_rate
        self.sell_rate = sell_rate
        self.record_trades = record_trades

        self.cash = 1.0
        self.previous_nav = 1.0

        # code -> (复权份额, 最近有效估值价)
        # 份额只在成交时改变，非调仓日的权重随价格自然漂移。
        self.positions = {}
        self.daily_rows = []
        self.trade_rows = []

    def _rebalance(self, day, target, quotes):
        """
        按成交时点估值，根据实际持仓执行目标调仓

        输入:
        day: datetime.date
            实际成交日, 比如 next_open 模式下，它是信号日之后的第一个交易日
        target: dict[str, float]
            股票代码到目标权重的映射。如0.40表示目标仓位为组合净值的 40%
        quotes: dict[str, Quote]
            股票代码到当日报价的映射，包含成交价、估值价和买卖权限
        
        输出:
        cost:
        turnover:
        """
        current_values = {}

        # 先按成交参考价计算调仓前市值 current_values, 价格缺失时沿用上次估值
        # 次日开盘模式在这里使用开盘价，收盘价只用于日终估值
        for code, (quantity, last_price) in self.positions.items():
            quote = quotes.get(code)
            price = (
                quote.fill_price
                if quote is not None and quote.fill_price is not None
                else last_price
            )
            current_values[code] = quantity * price

        # 调仓前账户净值
        nav_before = self.cash + sum(current_values.values())
        if nav_before <= 0:
            raise ValueError(f"{day} 调仓前净值必须大于零")

        # 创建计划订单orders, 单位是金额，正数是计划买入，负数是计划卖出
        # positions: dict[str, tuple], 股票代码->(复权份额, 最近有效估值价)
        orders = {}
        for code in sorted(self.positions.keys() | target.keys()):
            quote = quotes.get(code)
            if quote is None or quote.fill_price is None:
                continue

            # 目标表中未出现的老持仓目标权重为零
            desired = nav_before * target.get(code, 0.0)
            change = desired - current_values.get(code, 0.0)

            # 正数买入，负数卖出; 只能卖出已有持仓; 受停牌或涨跌停限制的订单保持原持仓
            if (change > 0 and quote.can_buy) or (change < 0 and quote.can_sell):
                orders[code] = change

        # 先计入可成交卖单的净所得，再按可用资金安排买入
        sell_amount = - sum(value for value in orders.values() if value < 0)
        requested_buys = sum(value for value in orders.values() if value > 0)
        cash_after_sells = self.cash + sell_amount * (1 - self.sell_rate)

        buy_scale = 1.0
        if requested_buys > 0:
            # 买入要预留手续费。现金不足时，所有买单同比例缩减。
            buy_scale = min(1.0, cash_after_sells / (requested_buys * (1 + self.buy_rate)))

        # 把计划订单orders换成实际成交额，再更新每只股票的持仓份额和成交记录
        buy_amount = 0.0
        for code, order in orders.items():
            # 从计划订单得到实际成交额, 计划买单需要缩放
            trade_value = order * buy_scale if order > 0 else order
            if trade_value == 0:
                continue

            price = quotes[code].fill_price
            new_value = current_values.get(code, 0.0) + trade_value

            # 用实际成交额更新持仓份额
            # 市值和成交额均按同一个成交价计算，所以相加后可换回复权份额
            # 清仓时用 pop 从持仓字典移除股票; 仍有持仓时，存入 (新份额, 本次成交价)
            if new_value <= 0:
                self.positions.pop(code, None)
            else:
                self.positions[code] = (new_value / price, price)

            if trade_value > 0:
                buy_amount += trade_value
            if self.record_trades:
                self.trade_rows.append((day, code, price, trade_value))

        # 卖出费用已在 cash_after_sells 中扣除
        # max 用于消除买满时可能出现的微小浮点尾差
        self.cash = max(0.0, cash_after_sells - buy_amount * (1 + self.buy_rate))
        cost = buy_amount * self.buy_rate + sell_amount * self.sell_rate
        turnover = (buy_amount + sell_amount) / nav_before
        return cost, turnover

    def step(self, day, quotes):
        """
        推进组合一个交易日, 按顺序执行
            1. 检查今天是否调仓 
            2. 按收盘价估值 
            3. 记录当天的净值和收益
        """
        target = None

        # 多个信号可能映射到同一成交日，执行当天最后一张目标表。
        # pending: tuple, (实际成交日, 目标权重字典)
        while self.pending is not None and self.pending[0] == day:
            target = self.pending[1]
            self.pending = next(self.schedule, None)

        # 有调仓计划就成交
        cost, turnover = 0.0, 0.0
        if target is not None:
            cost, turnover = self._rebalance(day, target, quotes)

        # 对调仓后的持仓做日终估值
        position_value = 0.0
        for code, (quantity, last_price) in self.positions.items():
            quote = quotes.get(code)
            price = last_price

            # 估值优先级为当日收盘价mark_price、当日成交参考价fill_price、最近有效估值价last_price
            if quote is not None:
                if quote.mark_price is not None:
                    price = quote.mark_price
                elif quote.fill_price is not None:
                    price = quote.fill_price

            # 估值时只更新价格, 份额保持原值
            # 如果当天开盘买入，份额按开盘价确定，收盘市值按收盘价计算，所以开盘到收盘的涨跌会计入当天净值
            self.positions[code] = (quantity, price)
            position_value += quantity * price

        # 这里计算的日终净值是 扣费后的现金加持仓市值
        nav = self.cash + position_value
        if nav <= 0: raise ValueError(f"{day} 日终净值必须大于零")

        self.daily_rows.append((
            day,
            nav,
            nav / self.previous_nav - 1,
            turnover,
            cost,
            position_value / nav,
            self.cash / nav,
        ))
        self.previous_nav = nav  # 更新前净值, 便于计算下一交易日日收益

    def result(self):
        """
        在回测结束后调用一次, 把逐日循环里积累的记录整理成一个 BacktestResult:
            包含日度净值表 daily、成交明细表 trades 和绩效指标 metrics
        """
        # 日度结果表
        daily = pl.DataFrame(
            self.daily_rows,
            schema={
                "date": pl.Date,
                "nav": pl.Float64,  # 日终净值
                "daily_return": pl.Float64,  # 日收益率
                "turnover": pl.Float64,  # 双边换手率
                "cost": pl.Float64,  # 当日交易费用
                "long_exposure": pl.Float64,  # 日终股票仓位
                "cash_weight": pl.Float64,  # 日终现金权重
            },
            orient="row",
        )

        # 实际成交表: 即使未开启成交记录，也返回具有相同结构的空表
        trades = pl.DataFrame(
            self.trade_rows,
            schema={
                "date": pl.Date,
                "code": pl.String,
                "fill_price": pl.Float64,
                "trade_value": pl.Float64,  # 实际买/卖金额, 买单有可能被缩放
            },
            orient="row",
        )
        return WindBacktestResult(daily, trades, performance_metrics(daily))


class WindBacktest:
    """基于 WindDB.parquet 的权重回测和因子评价"""

    def __init__(
        self,
        path,
        *,
        execution="same_close",
        limit_policy="auto",
        status_col="status",
        limit_col="limit",
    ):
        """
        execution: 确定成交时点, 均使用对应的复权价格
            same_close  信号当日收盘成交
            next_close  下一交易日收盘成交
            next_open   下一交易日开盘成交
            next_vwap   下一交易日按复权均价成交
        
        limit_policy
            auto             根据成交方式自动确定涨跌停限制
            ignore           忽略涨跌停限制
            close_proxy      使用收盘涨跌停状态限制买卖
            one_price_proxy  使用一字涨跌停状态限制买卖

        status_col
            交易状态字段。

        limit_col
            涨跌停状态字段, 1为涨停, -1为跌停, 0为正常。
        """
        if execution not in {"same_close", "next_close", "next_open", "next_vwap"}:
            raise ValueError(f"未知成交模式 {execution}")
        if limit_policy not in {"auto", "close_proxy", "one_price_proxy", "ignore"}:
            raise ValueError(f"未知涨跌停判断方式 {limit_policy}")

        self.execution = execution
        self.status_col = status_col
        self.limit_col = limit_col

        # 确定实际使用的涨跌停限制模式
        if limit_policy == "auto":
            limit_policy = (
                "close_proxy"
                if execution in {"same_close", "next_close"}
                else "ignore"
            )
        self.limit_policy = limit_policy

        source = pl.scan_parquet(path)
        names = set(source.collect_schema().names())
        required = {"date", "code", "adj_close", status_col}
        adj_close = pl.col("adj_close").cast(pl.Float64)

        # 根据涨跌停限制模式确定所需字段
        if self.limit_policy != "ignore":
            required.add(limit_col)
        if self.limit_policy == "one_price_proxy":
            required.update({"high", "low"})

        # 根据成交方式确定成交参考价格
        if execution == "next_open":
            required.add("adj_open")
            fill = pl.col("adj_open").cast(pl.Float64)
        elif execution == "next_vwap":
            if "adj_vwap" in names:
                fill = pl.col("adj_vwap").cast(pl.Float64)
            else:
                required.update({"vwap", "close"})
                vwap = pl.col("vwap").cast(pl.Float64)
                close = pl.col("close").cast(pl.Float64)

                # 按同日收盘价的复权比例，将均价转换到复权口径。
                fill = pl.when(
                    positive(vwap) & positive(close) & positive(adj_close)
                ).then(vwap * adj_close / close)
        else:
            fill = adj_close

        if missing := required - names:
            raise ValueError(f"行情缺少字段 {sorted(missing)}")

        # 统一行情主键类型
        self.source = source.with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("code").cast(pl.String),
        )

        # 有效交易状态
        valid_status = ["交易", "XD", "XR", "DR", "N"]
        tradable = pl.col(status_col).is_in(valid_status).fill_null(False)

        self.fill_price = pl.when(tradable).then(clean_price(fill)).otherwise(None)  # 成交参考价，排除停牌及无效价格
        self.mark_price = clean_price(adj_close)

        # 日期映射和远期收益共用全市场交易日历。
        # 单只股票缺报价时，不改变整个市场的交易日序号。
        self.calendar = (
            self.source.select("date")
            .drop_nulls()
            .unique()
            .sort("date")
            .collect()
            .with_row_index("session")
            .with_columns(pl.col("session").cast(pl.Int64))
        )
        self.days = self.calendar["date"].to_list()
        if not self.days:
            raise ValueError("行情文件没有有效交易日")

    def _execution_index(self, signal_day):
        """返回信号对应的成交日位置"""
        if self.execution == "same_close":
            index = bisect_left(self.days, signal_day)
            if index == len(self.days) or self.days[index] != signal_day:
                raise ValueError(f"{signal_day} 无法按当日收盘成交")
            return index

        # 取第一个严格晚于信号日期的交易日。
        return bisect_right(self.days, signal_day)

    def _schedule(self, weights):
        """
        按顺序生成 (实际成交日, {股票代码: 目标权重})
        返回一个生成器
        """
        rows = weights.select("date", "code", "weight").iter_rows()
        for signal_day, rows in groupby(rows, key=itemgetter(0)):
            index = self._execution_index(signal_day)
            if index == len(self.days):
                break
            yield self.days[index], {code: weight for _, code, weight in rows}

    def _quotes(self, first, last, codes, *, for_trading):
        """
        扫描所需日期和股票，按用途选取价格及成交权限
        first 和 last 是行情日期范围，包含首尾两天
        """
        quotes = self.source.filter(
            pl.col("date").is_between(first, last) & pl.col("code").is_in(codes)
        )
        columns = ["date","code", self.fill_price.alias("fill_price")]

        # IC检验只需要有效成交参考价
        if not for_trading:
            return quotes.select(columns)

        # 基础交易条件
        valid = self.fill_price.is_not_null()
        can_buy = can_sell = valid

        # 涨跌停限制
        if self.limit_policy != "ignore":
            limit = pl.col(self.limit_col)

            # 涨跌停标记必须有效
            known = limit.is_in([-1, 0, 1]).fill_null(False)
            up = limit == 1
            down = limit == -1

            # 仅限制一字涨跌停
            if self.limit_policy == "one_price_proxy":
                high = pl.col("high").cast(pl.Float64)
                low = pl.col("low").cast(pl.Float64)

                known = (known & positive(high) & positive(low) & (high >= low))
                up = up & (high == low)
                down = down & (high == low)

            # 涨停限制买入，跌停限制卖出
            can_buy = (valid & known & ~up).fill_null(False)
            can_sell = (valid & known & ~down).fill_null(False)

        return quotes.select(
            *columns,
            self.mark_price.alias("mark_price"),
            can_buy.alias("can_buy"),
            can_sell.alias("can_sell"),
        )


    def _run_books(self, books, *, end, buy_rate, sell_rate, record_trades):
        """
        回测调度器: 它决定回测哪些日期、读取哪些股票的行情，以及每天把哪份报价交给各个组合
        每个 PortfolioBook 独立计算成交、现金、持仓和净值

        books: dict, {"portfolio": weights}
        record_trades: bool, 否保存逐笔成交明细
        """
        for name, rate in (("buy_rate", buy_rate), ("sell_rate", sell_rate)):
            if not isfinite(rate) or not 0 <= rate < 1:
                raise ValueError(f"{name} 须为 [0, 1) 内的有限小数")

        first_signal = min(weights["date"].min() for weights in books.values())
        if first_signal < self.days[0]:
            raise ValueError("首个信号早于行情覆盖范围")

        if isinstance(end, str):
            end = date.fromisoformat(end)

        start = self._execution_index(first_signal)
        stop = len(self.days) if end is None else bisect_right(self.days, end)
        days = self.days[start:stop]
        if not days:
            raise ValueError("所选区间内没有可执行调仓的交易日")

        # 取各组所有目标股票的并集。旧持仓即使从后续权重表移除，
        # 仍在扫描范围内，可以继续估值及卖出。
        codes = pl.concat(
            [weights.select("code").unique() for weights in books.values()]
        )["code"].unique().to_list()

        quotes = self._quotes(days[0], days[-1], codes, for_trading=True).sort("date", "code").collect()
        if quotes.select(pl.struct("date", "code").is_duplicated().any()).item():
            raise ValueError("行情存在重复 date + code")

        # 给每个组合建立一个独立账户
        accounts = {
            name: PortfolioBook(
                schedule=self._schedule(weights),
                record_trades=record_trades,
                buy_rate=buy_rate,
                sell_rate=sell_rate,
            )
            for name, weights in books.items()
        }

        # 沿交易日历前进，每天共享一份报价
        quote_days = groupby(quotes.iter_rows(), key=itemgetter(0))
        current = next(quote_days, None)
        for day in tqdm(days):
            daily_quotes = {}
            if current is not None and current[0] == day:
                daily_quotes = {
                    code: Quote(fill, mark, buy, sell)
                    for _, code, fill, mark, buy, sell in current[1]
                }
                current = next(quote_days, None)

            # 非调仓日也调用 step，已有持仓仍需按日终价格估值。
            for account in accounts.values():
                account.step(day, daily_quotes)

        return {name: account.result() for name, account in accounts.items()}

    def run_weights(
        self,
        weights,
        *,
        end=None,
        buy_rate=0.0,
        sell_rate=0.0,
        record_trades=False,
    ):
        """回测一张 date、code、weight 格式的多头目标权重表"""
        return self._run_books(
            {"portfolio": weight_table(weights)},
            end=end,
            buy_rate=buy_rate,
            sell_rate=sell_rate,
            record_trades=record_trades,
        )["portfolio"]

    def evaluate_factor(self, factor, *, horizons=(1, 5, 20), min_obs=20):
        """计算逐日 IC、RankIC 和各收益期限的汇总"""
        horizons = tuple(horizons)
        if (
            not horizons
            or any(not isinstance(h, int) or h < 1 for h in horizons)
            or min_obs < 2
        ):
            raise ValueError("horizons 必须是正整数, min_obs 至少为 2")
        horizons = sorted(set(horizons))

        factor = keyed_table(
            factor, pl.col("factor").cast(pl.Float64)
        ).filter(
            pl.col("factor").is_finite()
            & pl.col("date").is_between(self.days[0], self.days[-1])
        )
        if factor.is_empty():
            raise ValueError("行情区间内没有有效因子值")

        calendar = self.calendar.lazy()

        # 把因子信号日映射到入场交易日，同时保留原始信号日用于截面分组
        if self.execution == "same_close":
            #用普通 join 匹配信号当天的交易日
            entries = factor.lazy().join(
                calendar.rename({"session": "entry_session"}),
                on="date",
                how="inner",
            )
        else:
            # 找到严格晚于信号日的第一个交易日
            entries = (
                factor.lazy().sort("date")
                .join_asof(
                    calendar.select(
                        pl.col("date").alias("execution_date"),
                        pl.col("session").alias("entry_session"),
                    ).sort("execution_date"),
                    left_on="date",
                    right_on="execution_date",
                    strategy="forward",
                    allow_exact_matches=False,
                )
                .drop_nulls("entry_session")
            )

        # 最晚信号还需要覆盖入场日和最长远期窗口
        last_index = min(
            len(self.days) - 1,
            bisect_right(self.days, factor["date"].max()) + horizons[-1],
        )
        prices = (
            self._quotes(
                factor["date"].min(),
                self.days[last_index],
                factor["code"].unique().to_list(),
                for_trading=False,
            )
            .drop_nulls("fill_price")
            .join(calendar, on="date", how="inner")
        )

        entries = entries.join(
            prices.select(
                pl.col("session").alias("entry_session"),
                "code",
                pl.col("fill_price").alias("entry_price"),
            ),
            on=["entry_session", "code"],
            how="inner",
            validate="m:1",
        )

        by_horizon = []
        for horizon in horizons:
            # 入场后第 h 个市场交易日为出场日
            # 两端都使用所选成交模式对应的价格
            daily = (
                entries.with_columns((pl.col("entry_session") + horizon).alias("exit_session"))
                .join(
                    prices.select(
                        pl.col("session").alias("exit_session"),
                        "code",
                        pl.col("fill_price").alias("exit_price"),
                    ),
                    on=["exit_session", "code"],
                    how="inner",
                    validate="m:1",
                )
                .with_columns((pl.col("exit_price") / pl.col("entry_price") - 1).alias("forward_return"))
                .filter(pl.col("forward_return").is_finite())
                .with_columns(
                    pl.col("factor").rank(method="average").over("date").alias("factor_rank"),
                    pl.col("forward_return").rank(method="average").over("date").alias("return_rank"),
                )
                .group_by("date")
                .agg(
                    pl.len().alias("n_obs"),
                    pl.corr("factor", "forward_return").alias("ic"),
                    pl.corr("factor_rank", "return_rank").alias("rank_ic"),
                )
                .filter(pl.col("n_obs") >= min_obs)
                .with_columns(
                    pl.lit(horizon).alias("horizon"),
                    pl.col("ic", "rank_ic").fill_nan(None),
                )
            )
            by_horizon.append(daily)

        daily = pl.concat(by_horizon).sort("horizon", "date").collect()

        # ICIR 为日度 IC 的均值除以样本标准差，采用未年化口径
        summary = (
            daily.group_by("horizon")
            .agg(
                pl.len().alias("signal_days"),
                pl.col("ic").count().alias("ic_days"),
                pl.col("ic").mean().alias("mean_ic"),
                pl.col("ic").std().alias("ic_std"),
                pl.col("rank_ic").mean().alias("mean_rank_ic"),
                pl.col("rank_ic").std().alias("rank_ic_std"),
            )
            .with_columns(
                pl.when(pl.col("ic_std") > 0).then(pl.col("mean_ic") / pl.col("ic_std")).alias("ic_ir"),
                pl.when(pl.col("rank_ic_std") > 0).then(pl.col("mean_rank_ic") / pl.col("rank_ic_std")).alias("rank_ic_ir"),
            )
            .sort("horizon")
        )
        return daily, summary

    def make_group_weights(
        self,
        factor,
        *,
        n_groups=5,
        rebalance="monthly",
        weighting="equal",
        size_col="流通市值",
    ):
        """生成由低到高的分组权重。每个调仓日每组权重合计为 1"""
        if not isinstance(n_groups, int) or n_groups < 2:
            raise ValueError("n_groups 必须是大于等于 2 的整数")

        if weighting == "equal":
            base = pl.lit(1.0)
        elif weighting == "cap":
            base = pl.col(size_col).cast(pl.Float64)
        else:
            raise ValueError("weighting 可选 equal 或 cap")

        if rebalance == "daily":
            signal_dates = self.days
        elif rebalance in {"weekly", "monthly"}:
            interval = "1w" if rebalance == "weekly" else "1mo"
            signal_dates = (
                self.calendar
                .group_by(pl.col("date").dt.truncate(interval).alias("period"))
                .agg(pl.col("date").max())
                .get_column("date")
                .to_list()
            )
        else:
            raise ValueError("rebalance 可选 daily、weekly 或 monthly")

        weights = (
            keyed_table(
                factor,
                pl.col("factor").cast(pl.Float64),
                base.alias("_base"),
            )
            .filter(
                pl.col("date").is_in(signal_dates)
                & pl.col("factor").is_finite()
                & positive(pl.col("_base"))
            )
            .filter(pl.len().over("date") >= n_groups)
            # 因子值相同时按股票代码打破平局，保证分组可复现。
            .sort("date", "factor", "code")
            .with_columns(
                (
                    1 + pl.int_range(0, pl.len()).over("date") * n_groups // pl.len().over("date")
                ).cast(pl.Int32).alias("group")
            )
            .with_columns(
                (pl.col("_base") / pl.col("_base").sum().over("date", "group"))
                .alias("weight")
            )
            .select("date", "code", "group", "weight")
        )

        if weights.is_empty():
            raise ValueError("没有满足调仓频率和样本数要求的分组截面")
        return weights

    def run_factor_groups(
        self,
        factor,
        *,
        n_groups=5,
        rebalance="monthly",
        weighting="equal",
        size_col="流通市值",
        end=None,
        buy_rate=0.0,
        sell_rate=0.0,
        record_trades=False,
    ):
        """生成分组权重，各组独立做多回测"""
        weights = self.make_group_weights(
            factor,
            n_groups=n_groups,
            rebalance=rebalance,
            weighting=weighting,
            size_col=size_col,
        )

        books = {
            group: weight_table(weights.filter(pl.col("group") == group))
            for group in range(1, n_groups + 1)
        }
        results = self._run_books(
            books,
            end=end,
            buy_rate=buy_rate,
            sell_rate=sell_rate,
            record_trades=record_trades,
        )
        return weights, results

    @staticmethod
    def run_long_short(group_results, *, long_group, short_group):
        """按交易日计算高组收益减低组收益，并对收益差逐日复利。"""
        if long_group == short_group:
            raise ValueError("两个分组必须不同")
        if long_group not in group_results or short_group not in group_results:
            raise ValueError("指定分组没有回测结果")

        high = group_results[long_group].daily.select(
            "date",
            pl.col("daily_return").alias("high_return"),
            pl.col("nav").alias("high_nav"),
        )
        low = group_results[short_group].daily.select(
            "date",
            pl.col("daily_return").alias("low_return"),
            pl.col("nav").alias("low_nav"),
        )

        daily = high.join(low, on="date", how="inner", validate="1:1")
        if daily.height != high.height or daily.height != low.height:
            raise ValueError("两个分组的回测交易日不一致")

        return (
            daily.sort("date")
            .with_columns(
                (pl.col("high_return") - pl.col("low_return"))
                .alias("long_short_return")
            )
            .with_columns(
                (1 + pl.col("long_short_return")).cum_prod()
                .alias("long_short_nav")
            )
        )



#%%
if __name__ == "__main__":
    import pandas as pd
    df_wgt = pd.read_excel(
        "D:/XYQuant2026/00000000【月更】仓位测算与重仓股策略/20261030/战胜股基指数策略跟踪/稳健型策略统计结果.xlsx",
        sheet_name="持仓",
        index_col=0
    ).rename_axis(index="date", columns="code")
    df_wgt = df_wgt.unstack().rename("weight").reset_index().dropna()
    df_wgt = df_wgt.sort_values(["date", "code"])

    df_wgt.groupby("date")["weight"].sum()

    path = "D:/CPResearch/market_data/WindDB.parquet"
    bt = WindBacktest(path, execution="same_close")
    result = bt.run_weights(
        df_wgt,
        end="2026-10-30",
        buy_rate=0.001,
        sell_rate=0.002,
        record_trades=True,
    )
    result.metrics
    result.daily.group_by(
        pl.col("date").dt.year()
    ).agg(
        ((1 + pl.col("daily_return")).product() - 1).alias("annual_return"),
        pl.len().alias("trading_days"),
    ).sort("date")

    # 因子测试
    fct_name, fct_sign = "ResidualVolatility", -1
    print(f"{fct_name}: {fct_sign}")
    df_fct = pd.read_csv(
        f"D:/XYQuant2026/20261103_社保_股票圆桌论坛子议题/data/因子值/{fct_name}.csv", 
        index_col=0
    ).rename_axis(index="date", columns="code")
    df_fct.index = pd.to_datetime(df_fct.index)
    df_fct = df_fct.loc["2009-12-31": "2026-10-30"]
    df_fct = (fct_sign * df_fct.unstack().rename("factor")).reset_index().dropna()

    bt = WindBacktest(path, execution="same_close")
    _, result = bt.run_factor_groups(
        df_fct,
        n_groups=10, 
        rebalance="monthly",
        end="2026-10-30",
    )
    result[10].daily
    # ic_daily, ic_summary = bt.evaluate_factor(df_fct)
    # tmp = bt.run_long_short(result, long_group=5, short_group=1)

    performance_metrics

    # 指数复现测试
    index_code = "000985.CSI"
    df_wgt = pd.read_parquet(
        "D:/CPResearch/market_data/index/中国A股指数月权重.parquet",
        filters=[("S_INFO_WINDCODE", "=", index_code)],
        columns=["S_CON_WINDCODE", "TRADE_DT", "I_WEIGHT"],
    ).rename(
        columns={"S_CON_WINDCODE": "code", "TRADE_DT": "date", "I_WEIGHT": "weight"}
    )
    df_wgt["date"] = pd.to_datetime(df_wgt["date"], format="%Y%m%d")
    df_wgt = df_wgt[df_wgt["date"].between("2019-12-31", "2026-09-30")]
    df_wgt["weight"] /= 100
    df_wgt.groupby("date").agg({"code": "count", "weight": "sum"})

    bt = WindBacktest(
        path, 
        execution="same_close", 
        limit_policy="ignore",
    )
    result = bt.run_weights(
        df_wgt,
        end="2026-10-30",
        record_trades=True,
    )
    result.daily
    result.metrics

