# Low-Level Logic Design (LLD)

## 1. Objective

Design the internal logic for a credit risk decision engine that:

- Scores borrower default risk (PD)
- Estimates loss severity (LGD)
- Estimates exposure at default (EAD)
- Computes expected credit loss (ECL)
- Applies stress scenarios
- Produces decision and pricing recommendation

This document focuses on executable logic and service interactions, not just high-level architecture.

## 2. Scope

Included:

- Single-loan scoring flow
- API request validation and response shaping
- Model loading and strict artifact requirements
- Core formulas and computation sequence
- Error handling and operational behavior

Out of current scope:

- Portfolio batch scoring pipeline
- IFRS 9 staging and lifetime term-structure logic
- Basel IRB capital equations
- Model retraining orchestration

## 3. Runtime Components and Responsibilities

1. API Layer
- File: api/main.py
- Validates request payload schema
- Calls domain services in deterministic sequence
- Returns normalized response fields

2. Model Loader
- File: services/model_loader.py
- Loads model artifacts from models folder
- Raises an error when an artifact is missing
- Enforces strict model-driven inference

3. PD Service
- File: services/pd_service.py
- Accepts borrower features
- Uses required PD model artifact

4. LGD Service
- File: services/lgd_service.py
- Uses required LGD model artifact

5. EAD Service
- File: services/ead_service.py
- Uses required EAD model artifact

6. ECL Service
- File: services/ecl_service.py
- Computes base ECL
- Computes stressed PD/LGD and stressed ECL

7. Decision Service
- File: services/decision_service.py
- Applies PD cut-off policy for approve or reject
- Produces risk-adjusted pricing signal

8. Monitoring Stub
- File: monitoring/drift.py
- Provides basic drift trigger logic
- Intended to evolve into production monitoring

9. UI Layer
- File: dashboard/streamlit_app.py
- Collects user inputs
- Invokes API endpoint
- Displays metrics and stress comparison charts

## 4. Input and Output Contract

Endpoint: POST /predict-risk

Input fields:

- income: borrower annual income, greater than 0
- loan_amount: requested loan amount, greater than 0
- credit_score: integer range 300 to 900
- utilization: ratio range 0 to 2
- delinquency_count: integer range 0 to 25
- current_balance: greater than or equal to 0
- undrawn_limit: greater than or equal to 0
- collateral_value: greater than or equal to 0
- ccf: range 0 to 1
- recovery_cost_ratio: range 0 to 0.9

Output fields:

- decision
- pd
- lgd
- ead
- ecl
- stressed_pd
- stressed_lgd
- stressed_ecl
- suggested_rate

## 5. Core Execution Sequence

Request lifecycle:

1. API receives payload.
2. Pydantic validates all constraints.
3. API builds PDInput object.
4. PD service predicts PD.
5. EAD service predicts EAD.
6. LGD service predicts LGD using EAD and collateral context.
7. ECL service computes ECL = PD x LGD x EAD.
8. Stress adjustment computes stressed PD and stressed LGD.
9. Stressed ECL computed with stressed factors.
10. Decision service applies approval threshold.
11. Pricing service computes suggested rate.
12. API rounds output and returns response.

Deterministic ordering is intentional because LGD depends on exposure context and ECL depends on all three factors.

## 6. Detailed Logic Per Service

### 6.1 PD Logic

Input features:

- income
- loan_amount
- credit_score
- utilization
- delinquency_count

Execution path:

- Load required artifact pd_model.joblib
- Build feature vector in fixed order
- Use predict_proba if available, else predict
- Clamp value to valid probability bounds

### 6.2 EAD Logic

Execution path:

- Load required artifact ead_model.joblib
- Predict EAD from current_balance, undrawn_limit, ccf
- Ensure non-negative result

### 6.3 LGD Logic

Execution path:

- Load required artifact lgd_model.joblib
- Predict LGD from collateral_value, exposure, recovery_cost_ratio
- Clamp to range 0 to 1

### 6.4 ECL and Stress Logic

- Base ECL = PD x LGD x EAD
- Stressed PD = min(PD x pd_multiplier, 1)
- Stressed LGD = min(LGD x lgd_multiplier, 1)
- Stressed ECL = stressed_PD x stressed_LGD x EAD

Default stress multipliers:

- PD multiplier = 1.5
- LGD multiplier = 1.2

### 6.5 Decision and Pricing Logic

Decision:

- APPROVE if PD is less than or equal to threshold
- REJECT otherwise

Default threshold:

- 0.20

Pricing:

- suggested_rate = base_rate + ecl_ratio + capital_charge_ratio + target_spread
- ecl_ratio = ECL / EAD, with zero-safe handling when EAD is zero

## 7. Model Artifact Enforcement

Model availability behavior:

- Missing artifact triggers explicit service failure
- API returns service-unavailable response for missing artifacts
- Inference is always model-driven and deterministic to trained artifacts

Operational requirement:

- Run training notebooks before starting production inference

## 8. Validation and Error Handling

Validation handled by schema:

- Domain constraints stop invalid financial inputs early
- Prevents negative exposure and impossible ranges

Operational errors:

- Invalid schema returns client error with field details
- Streamlit app surfaces API/network failures with user feedback

Numerical safety:

- Clamping and zero checks prevent divide-by-zero and out-of-bound probabilities

## 9. Data and Feature Contracts

Feature order must remain stable between training and inference.

Required invariant:

- PD model feature order at inference must match notebook training order
- Same rule for LGD and EAD models

If feature engineering evolves, inference adapters must be versioned with the model artifacts.

## 10. Performance Characteristics

Per-request behavior:

- Lightweight CPU-bound inference
- Single borrower scoring path
- No database dependency in current version

Expected latency profile:

- Sub-second under local environment with loaded models

Scale strategy:

- Stateless API workers behind load balancer
- Separate async process for monitoring and retraining workloads

## 11. Security and Governance Notes

Current baseline:

- No authentication on API endpoint
- No PII masking layer

Production hardening recommendations:

- Add authentication and authorization
- Add request auditing and trace IDs
- Encrypt data in transit and at rest
- Add model/version metadata to each response for auditability

## 12. Test Strategy

Current:

- Unit test exists for ECL and stress functions

Recommended extensions:

1. Unit tests for model inference paths using test artifacts
2. Unit tests for missing-artifact error propagation
3. API contract tests for valid and invalid payloads
4. Regression tests on key borrower profiles
5. Load tests for endpoint throughput

## 13. Deployment and Runtime Flow

Local startup sequence:

1. Install dependencies from requirements
2. Train models via notebooks to generate artifacts
3. Run API server
4. Run Streamlit dashboard
5. Submit loan inputs and inspect results

Runtime dependency map:

- Streamlit depends on API availability
- API depends on service modules
- Service modules optionally depend on model artifacts

## 14. Traceability Matrix (Business Question to Logic)

1. Will borrower default?
- Answered by PD service

2. How much loss if default happens?
- Answered by LGD and EAD services

3. What expected loss should bank hold?
- Answered by ECL service

4. What if macro stress worsens risk?
- Answered by stress adjustment path

5. Should loan be approved and at what price?
- Answered by decision and pricing service

## 15. File Reference Index

- [api/main.py](api/main.py)
- [services/model_loader.py](services/model_loader.py)
- [services/pd_service.py](services/pd_service.py)
- [services/lgd_service.py](services/lgd_service.py)
- [services/ead_service.py](services/ead_service.py)
- [services/ecl_service.py](services/ecl_service.py)
- [services/decision_service.py](services/decision_service.py)
- [monitoring/drift.py](monitoring/drift.py)
- [dashboard/streamlit_app.py](dashboard/streamlit_app.py)
- [notebooks/01_pd_training.ipynb](notebooks/01_pd_training.ipynb)
- [notebooks/02_lgd_training.ipynb](notebooks/02_lgd_training.ipynb)
- [notebooks/03_ead_training.ipynb](notebooks/03_ead_training.ipynb)
