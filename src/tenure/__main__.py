"""python -m tenure"""
import warnings

import pandas as pd

from tenure.analysis import cox, km_by, naive_vs_km, ph_check, time_varying_cox
from tenure.data import make_subscribers
from tenure.predict import compare

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)


def main() -> None:
    df = make_subscribers()
    print(f"subscribers={len(df)}  churned within the window={df.churned.mean():.1%}  (the rest are censored)")
    print("\n== typical tenure", naive_vs_km(df))
    for col in ("prepaid", "financed_device"):
        table, p = km_by(df, col)
        print(f"\n== Kaplan-Meier by {col} (log-rank p={p:.1e})\n{table.to_string()}")
    cph, summary = cox(df)
    print(f"\n== Cox proportional hazards (concordance {cph.concordance_index_:.3f})\n{summary.to_string()}")
    print("\n== proportional hazards test\n" + ph_check(cph, df).to_string())
    print("\n== time-varying financing effect (episodes split at 24 and 27 months)\n"
          + time_varying_cox(df).to_string())
    print("\n== P(churn within 12 months), scored against true outcomes\n" + compare(df).to_string(index=False))


if __name__ == "__main__":
    main()
