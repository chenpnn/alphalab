from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _fmt_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{value:.4f}"
    return str(value)


def factor_dashboard(
    result: Any,
    *,
    sections: list[str] | None = None,
    show: bool = True,
) -> dict[str, Any]:
    """Build an interactive Plotly dashboard for factor evaluation results."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    selected = set(
        sections
        or ["summary", "rank_ic", "portfolio", "turnover", "performance"]
    )
    figures: dict[str, Any] = {}

    long_short = result.long_short_returns.dropna()
    long_short_nav = (1.0 + long_short).cumprod()
    drawdown = long_short_nav / long_short_nav.cummax() - 1.0

    summary = pd.Series(
        {
            "多空累计收益": long_short_nav.iloc[-1] - 1.0 if len(long_short_nav) else np.nan,
            "多空最大回撤": drawdown.min() if len(drawdown) else np.nan,
            "多空日均收益": long_short.mean() if len(long_short) else np.nan,
            "多空日收益标准差": long_short.std() if len(long_short) else np.nan,
            "平均换手率": result.turnover.mean().mean()
            if not result.turnover.empty
            else np.nan,
        },
        name="value",
    )

    if "summary" in selected:
        fig = go.Figure(
            data=[
                go.Table(
                    header={"values": ["指标", "数值"]},
                    cells={
                        "values": [
                            summary.index.tolist(),
                            [_fmt_value(x) for x in summary.tolist()],
                        ]
                    },
                )
            ]
        )
        fig.update_layout(title="因子评估摘要")
        figures["summary"] = fig

    if "rank_ic" in selected and not result.rank_ic.empty:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("RankIC序列", "RankIC累计值"),
        )
        for col in result.rank_ic.columns:
            series = result.rank_ic[col].dropna()
            fig.add_trace(
                go.Scatter(x=series.index, y=series, mode="lines", name=col),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=series.index,
                    y=series.cumsum(),
                    mode="lines",
                    name=f"{col}累计",
                    showlegend=False,
                ),
                row=2,
                col=1,
            )
        fig.update_layout(title="RankIC分析", hovermode="x unified")
        figures["rank_ic"] = fig

    if "portfolio" in selected and not result.group_nav.empty:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            specs=[[{}], [{"secondary_y": True}]],
            subplot_titles=("分组净值", "多空净值与回撤"),
        )
        for col in result.group_nav.columns:
            if col == "LongShort":
                continue
            fig.add_trace(
                go.Scatter(x=result.group_nav.index, y=result.group_nav[col], mode="lines", name=col),
                row=1,
                col=1,
            )
        if len(long_short_nav):
            fig.add_trace(
                go.Scatter(x=long_short_nav.index, y=long_short_nav, mode="lines", name="LongShort"),
                row=2,
                col=1,
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=drawdown.index,
                    y=drawdown,
                    mode="lines",
                    name="LongShort回撤",
                    fill="tozeroy",
                ),
                row=2,
                col=1,
                secondary_y=True,
            )
        fig.update_layout(title="分层回测", hovermode="x unified")
        figures["portfolio"] = fig

    if "turnover" in selected and not result.turnover.empty:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=False,
            subplot_titles=("换手率序列", "平均换手率"),
        )
        for col in result.turnover.columns:
            fig.add_trace(
                go.Scatter(x=result.turnover.index, y=result.turnover[col], mode="lines", name=col),
                row=1,
                col=1,
            )
        mean_turnover = result.turnover.mean()
        fig.add_trace(
            go.Bar(x=mean_turnover.index, y=mean_turnover.values, name="平均换手率"),
            row=2,
            col=1,
        )
        fig.update_layout(title="换手率分析", hovermode="x unified")
        figures["turnover"] = fig

    if "performance" in selected and not result.performance.empty:
        perf = result.performance.reset_index().rename(columns={"index": "组合"})
        fig = go.Figure(
            data=[
                go.Table(
                    header={"values": perf.columns.tolist()},
                    cells={
                        "values": [
                            [_fmt_value(x) for x in perf[col].tolist()]
                            for col in perf.columns
                        ]
                    },
                )
            ]
        )
        fig.update_layout(title="组合绩效指标")
        figures["performance"] = fig

    if show:
        for fig in figures.values():
            fig.show()

    return {"summary": summary, "figures": figures}
