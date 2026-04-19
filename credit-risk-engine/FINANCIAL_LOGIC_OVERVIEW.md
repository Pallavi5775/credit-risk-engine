# Financial Logic Overview (Non-Technical)

## Purpose
This document explains the financial decision logic used in the credit risk workflow in plain business language.

The focus is not on code or algorithms. The focus is on how lending risk is identified, monitored, and controlled so portfolio losses stay within acceptable limits.

## Financial Problem Being Solved
A lender must answer one core question:

Should this customer be funded at this amount and price, given expected risk and portfolio limits?

If this is done poorly, there are two major financial failures:
1. Too much approval of weak borrowers leads to elevated charge-offs and capital erosion.
2. Too much rejection of good borrowers reduces growth and interest income.

So the business objective is balanced lending:
1. Protect downside losses.
2. Preserve profitable originations.

## Core Financial Logic Used

### 1. Probability of Default (PD)
Each account gets a default-risk estimate.

Financial meaning:
1. Higher PD means higher chance of non-payment.
2. PD is used for pricing, limits, approvals, and monitoring.

### 2. Loss Given Default (LGD)
If default happens, LGD estimates what share of exposure is likely not recovered.

Financial meaning:
1. Better collateral or recoveries reduce LGD.
2. Weak collateral increases expected loss severity.

### 3. Exposure at Default (EAD)
EAD estimates exposure outstanding when default occurs.

Financial meaning:
1. Higher EAD increases absolute loss potential.
2. EAD is key for limit management and capital planning.

### 4. Expected Loss (EL)
Expected Loss is the core risk-cost metric:

EL = PD x LGD x EAD

Financial meaning:
1. EL is the expected credit cost per account.
2. Portfolio EL informs provisioning, pricing discipline, and risk appetite.

### 5. Portfolio Tail Risk (VaR / Expected Shortfall)
Beyond average loss, the portfolio is stress-tested for bad scenarios.

Financial meaning:
1. VaR estimates a high-quantile loss threshold.
2. Expected Shortfall measures average loss beyond VaR.
3. These guide concentration limits and stress capital buffers.

## Why Drift Detection Is Financially Important
Borrower behavior and macro conditions change over time.

If the data profile shifts, an old model may misprice risk.

Financial consequence of not detecting drift:
1. Underestimated PD -> unexpected charge-offs.
2. Overestimated PD -> lost revenue from unnecessary declines.

So drift monitoring is used as an early warning for model freshness and portfolio protection.

## How Risk Factors Are Flagged (Business Interpretation)
The workflow explicitly flags high-risk business patterns such as:
1. High debt burden with weak credit quality.
2. Loan size disproportionately large vs borrower income.
3. Extreme borrower profiles relative to portfolio norms.

Financial use of flags:
1. Faster manual review prioritization.
2. Better exception controls.
3. More transparent credit policy decisions.

## Promotion Logic for Model Updates (Business Governance)
When drift occurs, a candidate model is retrained and compared against the current model.

Business rule:
1. Promote only if candidate shows meaningful improvement on recent labeled outcomes.
2. If performance is tied or weaker, keep the current model.
3. Human confirmation remains in the loop before final promotion.

Financial benefit:
1. Prevents unstable model churn.
2. Reduces governance risk.
3. Maintains consistency in credit policy execution.

## How AI Solved the Financial Problem Here
AI solved this as a decision-quality and loss-control problem, not just a prediction task.

### What AI contributed
1. Converted borrower and loan profiles into consistent risk signals (PD/LGD/EAD).
2. Quantified expected and tail loss to support portfolio-level financial controls.
3. Detected distribution changes early so model risk is managed before losses escalate.
4. Automated retrain-and-compare workflow to keep decisions aligned with current market behavior.
5. Added transparent risk flags so decision-makers can understand why risk is elevated.

### Financial outcome of using AI this way
1. Better risk-adjusted lending decisions.
2. Reduced probability of hidden model decay.
3. Improved governance and auditability of model changes.
4. More stable balance between growth and credit loss control.

## Plain Business Summary
This workflow uses AI to continuously answer a financial control question:

Are current lending decisions still economically correct under changing borrower behavior?

It does this by combining:
1. account-level expected loss logic,
2. portfolio stress risk monitoring,
3. drift detection,
4. controlled model refresh with challenger validation,
5. human-governed promotion.

The result is a practical credit risk operating model focused on profitability discipline, loss containment, and governance confidence.
