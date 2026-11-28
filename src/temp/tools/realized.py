"""
对应论文的公式 (4)–(6)

每天第 1 根 5 分钟 K 线，用当天首根开盘价做分母（close / open)
之后每一根用上一根的收盘价做分母
排除隔夜跳空和除权缺口，保证算出来的完全是“日内高频波动”
"""

import numpy as np
import pandas as pd


def realized_semivariance(bars: pd.DataFrame) -> pd.DataFrame:
    """已实现半方差

    按自然交易日拆分日内对数收益的正负半方差（未年化）
    """

    prices = bars[["open", "close"]].astype(float)

    # 为了不让 zed 报错, 采取这种写法
    idx = pd.DatetimeIndex(prices.index)
    day = idx.normalize()

    previous = prices["close"].groupby(day).shift().fillna(prices["open"])
    returns = pd.Series(np.log(prices["close"] / previous), index=prices.index)

    squared = pd.DataFrame(
        {
            "rsp": returns.clip(lower=0) ** 2,
            "rsn": returns.clip(upper=0) ** 2,
            "rv": returns**2,
        }
    )

    return squared.groupby(day).sum()
