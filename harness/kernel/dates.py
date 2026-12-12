"""Calendar arithmetic for agents. It knows the calendar, not the rules.

Whatever a rulebook could define (when a week starts, whether today counts, how a period compares
with the previous one) is a required argument with no default, so the agent must take it from the
rulebook of its split. Lunar dates are read from that split's calendar file.
"""
import calendar as _calendar
import datetime as dt

import pandas as pd

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def as_date(value):
    return pd.Timestamp(value).date()


class Period:
    """An inclusive range of whole days."""

    def __init__(self, start, end):
        self.start, self.end = as_date(start), as_date(end)
        if self.end < self.start:
            raise ValueError(f"period ends before it starts: {self.start} to {self.end}")

    @property
    def days(self):
        return (self.end - self.start).days + 1

    def mask(self, column):
        """Boolean mask for a date column. Times of day on the last day are included."""
        values = pd.to_datetime(column).dt.normalize()
        return (values >= pd.Timestamp(self.start)) & (values <= pd.Timestamp(self.end))

    def __repr__(self):
        return (f"{self.start}..{self.end}, {self.days} days, "
                f"{WEEKDAYS[self.start.weekday()]}-{WEEKDAYS[self.end.weekday()]}")


def day(value):
    return Period(value, value)


def shift(value, days=0, months=0, years=0):
    """Moves a date. A day missing from the target month becomes that month's last day."""
    value = as_date(value)
    total = value.year * 12 + value.month - 1 + months + years * 12
    year, month = total // 12, total % 12 + 1
    last = _calendar.monthrange(year, month)[1]
    return dt.date(year, month, min(value.day, last)) + dt.timedelta(days=days)


def month(year, number):
    return Period(dt.date(year, number, 1), dt.date(year, number, _calendar.monthrange(year, number)[1]))


def quarter(year, number):
    first = 3 * (number - 1) + 1
    return Period(month(year, first).start, month(year, first + 2).end)


def year(number):
    return Period(dt.date(number, 1, 1), dt.date(number, 12, 31))


def week_of(value, week_start):
    """The seven-day week containing a date. week_start: 'Mon' .. 'Sun', from the rulebook."""
    value = as_date(value)
    back = (value.weekday() - WEEKDAYS.index(week_start)) % 7
    first = value - dt.timedelta(days=back)
    return Period(first, first + dt.timedelta(days=6))


def last_n_days(n, end, include_end):
    """N consecutive days ending at `end`, or just before it. include_end comes from the rulebook."""
    last = as_date(end) if include_end else as_date(end) - dt.timedelta(days=1)
    return Period(last - dt.timedelta(days=n - 1), last)


def first_days_of_month(year_number, number, count):
    """The first `count` days of a month, stopping at the month's end."""
    whole = month(year_number, number)
    return Period(whole.start, min(whole.end, whole.start + dt.timedelta(days=count - 1)))


class LunarCalendar:
    """Lookups in the split's calendar file."""

    def __init__(self, path):
        self.table = pd.read_csv(path, parse_dates=["date"])

    def solar(self, lunar_year, lunar_month, lunar_day):
        """The solar date of a lunar date, using the regular (non-leap) month."""
        rows = self.table[
            (self.table.lunar_year == lunar_year) & (self.table.lunar_month == lunar_month)
            & (self.table.lunar_day == lunar_day) & ~self.table.lunar_leap.astype(str).str.lower().eq("true")
        ]
        if rows.empty:
            raise ValueError(f"no such lunar date in the calendar: {lunar_year}-{lunar_month}-{lunar_day}")
        return rows.date.iloc[0].date()

    def __repr__(self):
        return f"calendar {self.table.date.min().date()}..{self.table.date.max().date()}, columns {list(self.table.columns)}"
