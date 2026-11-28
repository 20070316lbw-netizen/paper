"""表 1 第 (1) 列：同周收益对 RSN、RSP 的固定效应面板回归

1. 1% / 99% 缩尾（Winsorize):
    对应论文 1.3 节，把 ret、rsn、rsp 超过 1%/99% 分位数的极端值压回边界
    (用 .clip() 而不是删行），避免少数暴涨暴跌周拉偏回归线
2. 年份 + 行业固定效应:
    用 pd.get_dummies(..., drop_first=True) 生成哑变量并加常数项，
    吸收不同年份的牛熊大势和行业基线差异
3. 按自然周聚类标准误:
    同一周里 12 只股票共享大盘冲击，残差不是独立的，
    所以用 cov_type="cluster" 按 429 个自然周聚类，避免高估显著性
"""

from pathlib import Path

import pandas as pd
from statsmodels.regression.linear_model import OLS

ROOT = Path(__file__).resolve().parents[1]
w = pd.read_csv(ROOT / "data/clean/weekly.csv", parse_dates=["week"])
w["year"] = w.week.dt.year.astype(str)

# 1. 全样本 1% / 99% 缩尾
for col in ("ret", "rsn", "rsp"):
    w[col] = w[col].clip(*w[col].quantile([0.01, 0.99]))

# 2. 拼装解释变量 + 年份/行业固定效应 + 常数项
X = pd.concat(
    [w[["rsn", "rsp"]], pd.get_dummies(w[["year", "industry"]], drop_first=True)],
    axis=1,
).astype(float)
X.insert(0, "const", 1.0)

# 3. OLS 估计 + 按自然周聚类的稳健标准误
fit = OLS(w.ret, X).fit(
    cov_type="cluster",
    cov_kwds={"groups": w.week, "use_correction": True},
    use_t=True,
)

ci = fit.conf_int()
est = (
    pd.DataFrame(
        {
            "estimate": fit.params,
            "se_week": fit.bse,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_week": fit.pvalues,
        }
    )
    .rename_axis("term")
    .reset_index()
)

out = ROOT / "outputs/tables"
out.mkdir(parents=True, exist_ok=True)
est.to_csv(out / "table1.csv", index=False)

print(f"N = {int(fit.nobs)}, R² = {fit.rsquared:.4f}")
print(est.loc[est.term.isin(["rsn", "rsp"])].to_string(index=False))
