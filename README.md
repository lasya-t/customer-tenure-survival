# customer-tenure-survival

How long do mobile subscribers stay, and what makes them leave? This project answers that with survival
analysis (lifelines) on subscriber lifetimes generated from a **known hazard model**, so every estimate can
be checked against the truth. Most customers haven't left yet when the data is pulled (they're censored),
and that's where the usual shortcuts go wrong.

## Data

12,000 subscribers who joined over five years. Observation ends at a fixed date, so 62% are still active
(censored). Monthly churn hazard = a baseline that falls with tenure × exp(effects):

| Effect | True log hazard ratio |
|---|---|
| prepaid | +0.9 |
| autopay | −0.5 |
| family plan | −0.4 |
| support calls in the last 90 days (each) | +0.25 |
| under 30 | +0.3 |
| **financed a phone** | **×0.25 during the 24-month lock-in, then ×4 for three months** after it's paid off |

The financing effect changes over time, so it breaks the proportional-hazards assumption on purpose.

## Results (`PYTHONPATH=src python -m tenure`)

**Typical tenure.** The true median is 45 months.

| Estimate | Value |
|---|---|
| average tenure of customers who left | 13.9 months |
| average observed months, all customers | 21.8 months |
| **Kaplan–Meier median** | **45 months** (true: 45) |
| Kaplan–Meier 12-month survival | 0.765 (true: 0.765) |

Averaging only the leavers understates tenure by a factor of three, because long-tenure customers are
mostly still active and so are missing from that average. Kaplan–Meier uses the censored customers for as
long as they were observed.

**Kaplan–Meier by group.** Prepaid customers keep 57.5% at 12 months vs 86.7% for postpaid. Financed customers
hold at 91.6% until month 24, then drop to 78.8% by month 30: the payoff wave.

**Cox proportional hazards** (concordance 0.727) recovers every true coefficient within its 95% interval, for
example prepaid 0.940 (true 0.90) and autopay −0.522 (true −0.50). Financing gets a single coefficient of
**−0.708**, which averages a strong protective phase and a strong risk phase into one misleading number.

**The proportional-hazards test catches it.** `financed_device` has a test statistic of 193 (p < 0.0001).
Splitting each financed customer's history at months 24 and 27 into episodes, and fitting a time-varying
Cox model, recovers both phases:

| | Estimated | True |
|---|---|---|
| financed, months 1–24 | −1.464 | −1.386 (×0.25) |
| financed, months 25–27 | +1.276 | +1.386 (×4) |

`support_calls_90d` also gets flagged (p = 0.037) even though its effect truly is proportional. With six tests,
one false alarm at 5% is about what you'd expect. Look at the size of the test statistic and plot the
residuals before restructuring a model.

**Predicting churn within 12 months**, scored on a 30% holdout against each customer's true outcome:

| Approach | AUC | Brier | Mean predicted | Actual |
|---|---|---|---|---|
| **Cox: 1 − S(12)** | 0.780 | 0.1485 | **0.232** | 0.240 |
| logistic, label = "churned at some point in the data" | 0.778 | 0.1688 | 0.381 | 0.240 |
| logistic, short follow-up counted as stayed | 0.785 | 0.1479 | 0.220 | 0.240 |
| logistic, drop customers without 12 months of history | 0.784 | 0.1474 | 0.254 | 0.240 |

All four rank customers about equally well, so **AUC hides the problem**. The mistakes show up in
calibration, which is what a retention budget is sized on. "Ever churned" mixes customers watched for one
month with customers watched for five years, and predicts 38% churn when the truth is 24%. Dropping customers
without a full year looks careful, but it's biased too: early leavers are always kept, while recent joiners
who are still here are dropped.

## Run

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m tenure
pytest -q
```
