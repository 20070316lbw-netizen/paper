from pathlib import Path

import pandas as pd

from temp import ROOT, read_qlib_feature, realized_semivariance

cal = pd.DatetimeIndex(
    pd.to_datetime(Path("data/raw/day.txt").read_text().splitlines())
)
s = read_qlib_feature(Path("data/raw/sh600519.bin"), cal)
print("茅台 Qlib 复权收盘最后 3 条:")
print(s.tail(3))

print(ROOT)
