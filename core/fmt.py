"""Format angka gaya Indonesia: pemisah ribuan titik, desimal koma."""
from __future__ import annotations


def num(x: float, decimals: int = 0) -> str:
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float, decimals: int = 1) -> str:
    return f"{num(x, decimals)}%"


def signed(x: float, decimals: int = 1, suffix: str = "") -> str:
    sign = "+" if x > 0 else ("−" if x < 0 else "±")
    return f"{sign}{num(abs(x), decimals)}{suffix}"
