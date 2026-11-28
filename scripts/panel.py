"""由 Qlib 复权日线与 5 分钟高频 CSV 构造表 1 所需的周度面板

周度划分用 W-TUE（周三至次周二):
    对应论文脚注 5，为了避开周末效应，每个交易周从上周三算到本周二
    对 Qlib 复权收盘价用 resample("W-TUE") 取每周最后一天，
    再用 pct_change(fill_method=None) 算简单周收益
    这样春节等整周休市留下的空周不会被错拼

日内只留“干净的 48 根”:
    A 股上午 09:35–11:30（24 根）+ 下午 13:05–15:00（24 根）
    剔除缺 K 线、停牌或价格/成交量异常的日子，防止脏数据拉低半方差

先加总、再年化、最后开方（论文公式 10):
    只保留凑齐 5 个完整交易日 的周（weeks.size().eq(5)），再和 Qlib 周收益按周二日期对齐
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from temp import ROOT, read_qlib_feature, realized_semivariance

RAW = ROOT / "data/raw"
CLEAN = ROOT / "data/clean"
OUT = ROOT / "outputs/tables"
CLEAN.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load((ROOT / "configs" / "pilot.yaml").read_text())
calendar = pd.DatetimeIndex(pd.to_datetime((RAW / "day.txt").read_text().splitlines()))

# A 股标准 48 个 5 分钟交易时点（上午 24 + 下午 24）
grid = set(pd.date_range("2000-01-01 09:35", periods=24, freq="5min").strftime("%H:%M"))
grid.update(
    pd.date_range("2000-01-01, 13:05", periods=24, freq="5min").strftime("%H:%M")
)

panels = []
audit = []

for industry, tickers in cfg["industries"].items():
    for ticker in tickers:
        # 1. 从 Qlib 复权收盘价计算周度简单收益率（周三至次周二）
        close = read_qlib_feature(RAW / f"{ticker}.bin", calendar)
        week_close = (
            close.reindex(calendar)
            .resample("W-TUE")
            .agg(lambda s: s.iloc[-1] if len(s) else np.nan)
        )
        ret = week_close.pct_change(fill_method=None).rename("ret")

        # 2. 读取该股所有年份的 5 分钟 CSV 并筛选完整交易日
        files = sorted(RAW.glob(f"{ticker}-????.csv"))
        bars = pd.concat(
            [
                pd.read_csv(f, usecols=["日期", "时间", "开盘", "收盘", "成交量"])
                for f in files
            ]
        ).sort_values(["日期", "时间"])

        groups = bars.groupby("日期")
        good_grid = groups["时间"].agg(lambda s: len(s) == 48 and set(s) == grid)
        valid_price = (
            ((bars["开盘"] > 0) & (bars["收盘"] > 0)).groupby(bars["日期"]).all()
        )
        good_day = good_grid & valid_price & (groups["成交量"].sum() > 0)

        bars = bars[bars["日期"].isin(good_day[good_day].index)].copy()
        prices = bars.rename(columns={"开盘": "open", "收盘": "close"})[
            ["open", "close"]
        ]
        prices.index = pd.DatetimeIndex(
            pd.to_datetime(bars["日期"] + " " + bars["时间"]), name="date"
        )

        # 3. 算日度半方差 -> 聚合完整 5 日周并年化开方（公式 10）-> 对齐周收益
        daily_rs = realized_semivariance(prices)
        weeks = daily_rs.resample("W-TUE")
        w = np.sqrt(252 / 5 * weeks[["rsn", "rsp"]].sum(min_count=5))
        w = w.loc[weeks.size().eq(5)].join(ret).dropna()
        w = w[w.index.year.isin(cfg["years"])]

        panels.append(w.assign(ticker=ticker, industry=industry))
        audit.append({"ticker": ticker, "valid_days": len(daily_rs), "weeks": len(w)})

panel = pd.concat(panels).sort_index()
panel.to_csv(CLEAN / "weekly.csv", index_label="week")
pd.DataFrame(audit).to_csv(OUT / "coverage.csv", index=False)

print(
    f"完成！共 {len(panel)} 个公司周，{panel.index.nunique()} 个自然周，{panel.ticker.nunique()} 只标的"
)
print(panel.head())
