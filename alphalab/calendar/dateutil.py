from pathlib import Path
from typing import Literal

import pandas as pd


Period = Literal["D", "W", "M", "Q", "S", "Y"]
DateRule = Literal["first", "last"]

CALENDAR_DIR = Path(__file__).resolve().parent
CALENDAR_FILE_CANDIDATES = (
    "交易日历.xlsx",
    "交易日.xlsx",
    "trading_calendar.xlsx",
)
VALID_PERIODS = {"D", "W", "M", "Q", "S", "Y"}


def _find_calendar_file() -> Path:
    for name in CALENDAR_FILE_CANDIDATES:
        path = CALENDAR_DIR / name
        if path.exists():
            return path

    expected = ", ".join(CALENDAR_FILE_CANDIDATES)
    raise FileNotFoundError(
        f"trading calendar Excel file not found in {CALENDAR_DIR}. "
        f"Expected one of: {expected}"
    )


def _load_trading_days() -> pd.DatetimeIndex:
    frame = pd.read_excel(_find_calendar_file())
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("trading calendar Excel file is empty")

    dates = pd.to_datetime(frame.iloc[:, 0].dropna())
    return pd.DatetimeIndex(dates.dt.normalize()).drop_duplicates().sort_values()


TRADING_DAYS = _load_trading_days()


class TDays:
    """Trading calendar backed by the bundled Excel file."""

    def __init__(self, trading_days=None):
        if trading_days is None:
            self.trading_days = TRADING_DAYS
        else:
            self.trading_days = trading_days

    def is_trading_day(self, date) -> bool:
        """Return whether ``date`` is a trading day."""
        date = pd.to_datetime(date).normalize()
        return date in self.trading_days

    @staticmethod
    def _check_period(period: Period) -> None:
        if period not in VALID_PERIODS:
            raise ValueError("period must be one of 'D', 'W', 'M', 'Q', 'S', 'Y'")

    @staticmethod
    def _align_position(date, days: pd.DatetimeIndex) -> int:
        """Return current-date position, or previous trading-date position."""
        date = pd.to_datetime(date).normalize()
        left = days.searchsorted(date, side="left")
        if left < len(days) and days[left] == date:
            return int(left)

        pos = left - 1
        if pos < 0:
            raise IndexError("date is before calendar range")
        return int(pos)

    def tdaysoffset(
        self,
        offset: int,
        start_date,
        period: Period = "D",
    ) -> pd.Timestamp:
        """Offset from ``start_date`` by trading periods.

        If ``start_date`` is a trading period, offset starts from that period.
        If not, ``start_date`` is first aligned to the previous trading period.
        Negative offsets are allowed.
        """
        self._check_period(period)
        days = (
            self.trading_days
            if period == "D"
            else self.tdays(
                self.trading_days.min(),
                self.trading_days.max(),
                period=period,
            )
        )

        pos = self._align_position(start_date, days)
        target = pos + int(offset)
        if target < 0 or target >= len(days):
            raise IndexError("offset result is outside calendar range")
        return days[target]

    def tdays(
        self,
        start_date,
        end_date,
        period: Period = "D",
        date_rule: DateRule = "last",
    ) -> pd.DatetimeIndex:
        """Return trading days between ``start_date`` and ``end_date`` inclusively."""
        self._check_period(period)
        if date_rule not in {"first", "last"}:
            raise ValueError("date_rule must be 'first' or 'last'")

        start = pd.to_datetime(start_date).normalize()
        end = pd.to_datetime(end_date).normalize()
        if start > end:
            return pd.DatetimeIndex([])

        days = self.trading_days[
            (self.trading_days >= start) & (self.trading_days <= end)
        ]
        if period == "D" or days.empty:
            return days

        s = pd.Series(days, index=days)
        if period == "S":
            keys = pd.Index([f"{d.year}-H{1 if d.month <= 6 else 2}" for d in days])
            grouped = s.groupby(keys)
        else:
            pandas_period = {"W": "W", "M": "M", "Q": "Q", "Y": "Y"}[period]
            grouped = s.groupby(days.to_period(pandas_period))

        selected = grouped.first() if date_rule == "first" else grouped.last()
        return pd.DatetimeIndex(selected.to_numpy()).sort_values()

    def tdayscount(self, start_date, end_date) -> int:
        """Count trading days between two dates inclusively."""
        return len(self.tdays(start_date, end_date))

    def as_frame(self) -> pd.DataFrame:
        """Return calendar as a DataFrame."""
        return pd.DataFrame({"date": self.trading_days})


TradingCalendar = TDays
