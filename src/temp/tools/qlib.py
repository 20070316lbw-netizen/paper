"""Qlib 原生二进制行情字段读取

.bin 文件的结构为:
    (<f4)数组, 第 0 个数字表示交易日历 (day.txt) 第起始下标偏移量, 后面
    跟着连续每个交易日的复权收盘价格
    open.day.bin、adjclose.day.bin、volume.day.bin、vwap.day.bin 等
    都统一放在 features/<股票代码>/ 下面，且二进制格式完全一样
"""

from pathlib import Path

import numpy as np
import pandas as pd


def read_qlib_feature(path: Path, calendar: pd.DatetimeIndex) -> pd.Series:
    """返回 .bin 文件 的数据, 传 .bin 文件并且将内容还原成 pd.Series"""
    raw = np.frombuffer(Path(path).read_bytes(), dtype="<f4")
    start = int(raw[0])
    end = start + len(raw) - 1

    return pd.Series(
        raw[1:].astype(float),
        index=calendar[start:end].rename("date"),
        name=Path(path).name.split(".")[0],
    )
