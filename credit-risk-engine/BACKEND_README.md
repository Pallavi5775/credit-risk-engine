# Credit Risk Engine - Backend Implementation Guide

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Core Components](#core-components)
3. [Data Flow](#data-flow)
4. [Low-Level Design Flows](#low-level-design-flows)
5. [API Endpoints](#api-endpoints)
6. [Model Training Pipeline](#model-training-pipeline)
7. [Risk Simulation Engine](#risk-simulation-engine)
8. [Feature Engineering](#feature-engineering)
9. [Error Handling & Logging](#error-handling--logging)
10. [Running the Backend](#running-the-backend)
11. [Key Design Decisions](#key-design-decisions)

---

## Architecture Overview

The backend is built on a **three-tier architecture**:

```
┌─────────────────────────────────────────────────┐
│          Streamlit Dashboard (Frontend)         │
└──────────────────┬──────────────────────────────┘
                   │ HTTP (POST requests)
┌──────────────────▼──────────────────────────────┐
│   FastAPI REST Server (api/main.py)             │
│  ├─ /score    : Single loan scoring            │
│  └─ /portfolio: Portfolio risk analysis        │
└────┬─────────┬─────────┬───────────────────────┘
     │         │         │
     ▼         ▼         ▼
┌─────────┐ ┌─────────┐ ┌──────────┐
│ Models  │ │ Risk    │ │ Features │
│ Layer   │ │ Engine  │ │ Engine   │
└─────────┘ └─────────┘ └──────────┘
```

---

## Core Components

### 1. **API Layer** (`api/main.py`)

FastAPI-based REST server that exposes two main endpoints:

#### **Initialization**
- Loads pre-trained Logistic Regression model from `models/saved/pd_bundle.pkl`
- Bundle contains:
  - `model`: Fitted LogisticRegression classifier
  - `feature_bounds`: Min/max values for each feature (used for clipping)
- If bundle not found, falls back to loading from `models/saved/pd_model.pkl`

#### **Key Function: `predict_pd()`**
```python
def predict_pd(model, X: pd.DataFrame, feature_bounds: dict | None = None) -> pd.Series:
```

**Purpose**: Robust probability of default prediction with out-of-distribution handling

**Process**:
1. Convert all features to numeric (raise error if non-numeric values found)
2. **Keep input values inside the range seen during training**
  - Simple idea: if the model learned income values between 40,000 and 120,000, we do not let new values go outside that range.
  - Example:
    - New income = 20,000 -> we use 40,000
    - New income = 95,000 -> we use 95,000 (no change)
    - New income = 250,000 -> we use 120,000
  - Why this helps: very large or very small values can push the model to extreme predictions (like PD ~ 1.0 for almost everyone).

3. **Get default probability using a safe fallback order**
  - First choice: `predict_proba()` -> gives direct probability (best case).
  - If not available: `decision_function()` -> convert score to probability using sigmoid.
  - Last option: `predict()` -> use raw class output (0/1) as float.
  - Example:
    - If `predict_proba()` returns [0.82, 0.18], PD = 0.18.
    - If only score is available (say score = -1.5), sigmoid(score) ~ 0.18.

4. **Handle special model outputs so API does not break**
  - One-class model case:
    - If model has only class `1`, PD for all rows = 1.0.
    - If model has only class `0`, PD for all rows = 0.0.
  - Normal binary model case:
    - Use probability of class `1` as PD.
  - This guarantees stable output format for all model shapes.

**Returns**: `pd.Series` of PD values (probability 0-1) indexed by input rows

---

### 2. **Model Layer** (`models/` directory)

#### **2a. Model Training** (`models/train.py`)

**Overview**: Trains a Logistic Regression model on historical loan defaults

**Process**:
```
Load sample_data.csv
     ↓
Label default status (1 if "Charged Off"/"Default", else 0)
     ↓
Generate features (income, DTI, credit score)
     ↓
Compute feature bounds (min/max for each feature)
     ↓
Train LogisticRegression(max_iter=1000)
     ↓
Save model + bounds → pd_bundle.pkl
```

**Key Outputs**:
- `models/saved/pd_model.pkl`: Trained model
- `models/saved/pd_bundle.pkl`: Model + metadata (feature bounds, feature names)

**Feature Selection**:
- Primary (if Excel model columns exist): `["income", "DTI", "score"]`
- Fallback: `["loan_amount", "interest_rate", "term", ..., "delinquencies_last_12m"]`

**Diagnostics Logged**:
- Class balance (# of defaults vs. non-defaults)
- Feature statistics (mean, std, min, max)
- Sample predicted PDs on training data

#### **2b. Probability of Default (PD)** 

Already covered in API layer's `predict_pd()` function

#### **2c. Loss Given Default (LGD)** (`models/lgd_model.py`)

**Function**: `calculate_lgd(df)`

**Logic**:
```
LGD = 1 - (Recoveries / Loan Amount)
```

**Behavior**:
- If `recoveries` and `loan_amount` columns exist: Compute LGD per row
- If columns missing: Return default LGD = 0.45 for all rows
- **In portfolio endpoint**: Preserves user-provided LGD values, backfills missing with model LGD

**Range**: [0, 1] (clipped)

#### **2d. Exposure at Default (EAD)** (`models/pd_model.py`)

**Function**: `calculate_ead(df)`

**Logic**:
```
EAD = Loan Amount (or credit limit if available)
```

**Behavior**:
- Returns loan amount from input if available
- Used to scale the loss impact of defaults

---

### 3. **Risk Engine** (`risk/var_model.py`)

#### **Function: `simulate_credit_var()`**

**Purpose**: Simulate portfolio Value at Risk (VaR) and Expected Shortfall (ES)

**Mathematical Foundation**: **Gaussian Copula with Systematic Risk**

**Process**:

1. **Input Validation & Clipping**
   ```
   PD  ∈ [1e-6, 1-1e-6]    (avoid numerical extremes)
   LGD ∈ [0, 1]
   EAD ∈ [0, ∞)
   ρ (correlation) ∈ [1e-6, 0.999999]
   ```

2. **Monte Carlo Simulation Loop** (for each of N simulations)
   ```
   Z ~ N(0, 1)  [Systematic risk factor - common to all loans]
   
   For each loan i:
       Z_i ~ N(0, 1)  [Idiosyncratic risk factor]
       
       Conditional PD:
       PD_cond = Φ((Φ^-1(PD_i) - √ρ * Z) / √(1 - ρ))
       
       Default? = Bernoulli(PD_cond)
   
   Portfolio Loss = Σ(Default_i * LGD_i * EAD_i)
   ```

3. **Risk Metrics Calculation**
   ```
   VaR = Percentile(Losses, confidence * 100)
      e.g., VaR at 99% = 99th percentile of all simulated losses
   
   ES (Expected Shortfall) = Mean(Losses | Losses ≥ VaR)
      = Average of losses in the tail
   ```

**Parameters**:
- `df`: DataFrame with columns `["PD", "LGD", "EAD"]`
- `rho`: Asset correlation (default 0.2)
  - Higher ρ → more systematic risk → fatter tail
  - Typical: 0.15-0.25 for corporate loans
- `sims`: Number of Monte Carlo simulations (default 1000, recommended 10k-20k for production)
- `correlation_col`: Column name for per-loan correlation (optional; if None, uses scalar `rho`)
- `confidence`: VaR confidence level (default 0.99 for 99% VaR)

**Returns**:
- `VaR`: Value at Risk (worst loss at given confidence)
- `ES`: Expected Shortfall (average tail loss)
- `losses`: Array of all simulated portfolio losses (useful for analysis)

**Key Implementation Detail**: 
- Tail selection uses `losses >= VaR` (not strictly `>`), ensuring ES always ≥ VaR
- Fallback to VaR if tail is empty (edge case for small portfolios)

---

### 4. **Feature Engineering** (`features/feature_engineering.py`)

**Function**: `generate_features(df)`

**Purpose**: Normalize and compute derived features from raw input data

**Column Mapping Logic**:

| Feature | Priority Order | Fallback |
|---------|---|---|
| `income` | `Income` → `annual_income` | 0 |
| `DTI` | `DTI` → computed from `total_debt/annual_income` | 0 |
| `score` | `Score` → `credit_bureau_score` | 0 |
| `loan_amount` | `Loan` → `loan_amount` | 0 |

**Process**:
1. Check if feature already exists; skip if present and non-null
2. Check for priority columns (e.g., `Income`, then `annual_income`)
3. Compute derived features if needed (e.g., DTI from debt columns)
4. Default to 0 if no source columns found

**Logging**: Logs which columns were used/computed for each feature

---

### 5. **Monitoring & Logging** (`monitoring/logging.py`)

**Function**: `log_prediction(record)`

**Purpose**: Record all predictions for audit and analysis

**Logged Data**:
- Input features (income, DTI, score)
- Model outputs (PD, LGD, EAD)
- Expected Loss (EL = PD × LGD × EAD)
- Timestamp
- API endpoint called

---

## Data Flow

### **Single Loan Scoring** (`POST /score`)

```
Frontend Dashboard
        │
        ▼
POST /score {income, DTI, score, ...}
        │
        ▼
Generate Features (map columns)
        │
        ▼
Extract feature matrix X
        │
        ▼
Predict PD [clip to bounds]
        ├─ LGD from model
        ├─ EAD from loan amount
        └─ EL = PD × LGD × EAD
        │
        ▼
Log prediction
        │
        ▼
Return {PD, LGD, EAD, EL}
```

### **Portfolio Risk Analysis** (`POST /portfolio`)

```
Frontend Dashboard
        │
        ▼
POST /portfolio {file_path, sims, rho, confidence}
        │
        ▼
Load CSV from file_path
        │
        ▼
Map column names (Loan→loan_amount, Score→score, ...)
        │
        ▼
Generate features for all rows
        │
        ▼
Predict PD for all loans [clipped to bounds]
        │
        ├─ Preserve user-provided LGD (backfill missing)
        ├─ Calculate EAD
        └─ Calculate EL per row
        │
        ▼
Simulate portfolio VaR/ES [Gaussian copula]
        │ (N simulations × (N loans × per-loan corr))
        │
        ▼
Aggregate results:
        ├─ Total Exposure = Σ(EAD)
        ├─ Expected Loss = Σ(EL)
        ├─ VaR (portfolio)
        └─ ES (portfolio)
        │
        ▼
Return metrics + full portfolio data
```

---

## Low-Level Design Flows

This section details the internal logic of each critical component with step-by-step execution flows.

### **1. Feature Prediction: `predict_pd()` - Detailed Logic**

```
INPUT: model, X (DataFrame), feature_bounds (dict)
─────────────────────────────────────────────────────

STEP 1: Convert to Numeric
─────────────────────────
  X_num = X.apply(pd.to_numeric, errors="coerce")
  
  ✓ SUCCESS: All values numeric
    └─ Continue to STEP 2
  
  ✗ FAILURE: Some NaN values found
    └─ Extract bad_rows with any NaN
    └─ RAISE ValueError with row indices
    └─ API catches → Return 400 Bad Request

STEP 2: Feature Clipping (Robustness)
──────────────────────────────────────
  FOR each column in feature_bounds:
    col_min = feature_bounds[col]["min"]
    col_max = feature_bounds[col]["max"]
    
    FOR each row:
      IF X_num[row, col] < col_min:
        clipped_count++
        X_num[row, col] = col_min
      
      IF X_num[row, col] > col_max:
        clipped_count++
        X_num[row, col] = col_max
    
    IF clipped_count > 0:
      LOG WARNING: "Clipped N values in '{col}' to [min, max]"
  
  └─ Continue to STEP 3

STEP 3: Extract Probabilities (Model Hierarchy)
────────────────────────────────────────────────

  Attempt 1: Use predict_proba()
  ───────────────────────────────
    IF model has predict_proba method:
      proba = model.predict_proba(X_num)  [Call model]
      
      CHECK: One-class model?
        IF len(model.classes_) == 1:
          only_class = model.classes_[0]
          IF only_class == 1:
            RETURN [1.0, 1.0, ..., 1.0]
          ELSE:
            RETURN [0.0, 0.0, ..., 0.0]
      
      CHECK: Output shape
        IF proba.shape[1] >= 2:
          RETURN proba[:, 1]  [Class 1 probabilities]
        
        IF proba.shape[1] == 1:
          RETURN proba[:, 0]  [Single column]
        
        ELSE:
          RAISE ValueError("Unexpected shape")
  
  Attempt 2: Use decision_function() + Sigmoid
  ──────────────────────────────────────────────
    ELSE IF model has decision_function:
      scores = model.decision_function(X_num)
      RETURN 1.0 / (1.0 + exp(-scores))  [Sigmoid transform]
  
  Attempt 3: Use predict()
  ────────────────────────
    ELSE IF model has predict:
      preds = model.predict(X_num)
      RETURN preds.astype(float)
  
  FALLBACK: No prediction method
  ───────────────────────────────
    RAISE ValueError("No supported method")
    [API catches → Return 400]

STEP 4: Apply Clipping to Output
─────────────────────────────────
  PD = pd.Series(probabilities).clip(lower=0.0, upper=1.0)
  
  └─ Continue to STEP 5

STEP 5: Return
──────────────
  RETURN pd.Series indexed by original rows

OUTPUT: pd.Series of PD values ∈ [0, 1]
```

---

### **2. Feature Engineering: `generate_features()` - Detailed Logic**

```
INPUT: df (DataFrame with raw columns)
───────────────────────────────────────

PROCESS: For each derived feature (income, DTI, score)
─────────────────────────────────────────────────────

Feature: income
───────────────
  1. CHECK: Does 'income' column already exist?
     ✓ YES: Skip (feature already present)
     ✗ NO: Continue to step 2
  
  2. CHECK: Does 'Income' column exist?
     ✓ YES: df['income'] = df['Income']
            LOG "income set from Income"
            Continue to next feature
  
  3. CHECK: Does 'annual_income' column exist?
     ✓ YES: df['income'] = df['annual_income']
            LOG "income set from annual_income"
            Continue to next feature
  
  4. DEFAULT (no source found):
     df['income'] = 0
     LOG "income set to 0 (missing columns)"

Feature: DTI (Debt-to-Income)
──────────────────────────────
  1. CHECK: Does 'DTI' column already exist and is non-null?
     ✓ YES + non-null: Skip (feature already present)
     ✗ NO or null: Continue to step 2
  
  2. CHECK: Do 'total_debt' AND 'annual_income' exist?
     ✓ YES (both exist):
        TRY:
          df['DTI'] = df['total_debt'] / df['annual_income']
          LOG "DTI calculated from total_debt and annual_income"
        EXCEPT (division by zero, null values):
          df['DTI'] = 0
          LOG "DTI calculation failed; set to 0"
     
     ✗ NO (missing columns): Continue to step 3
  
  3. CHECK: Does 'DTI' column exist at all?
     ✓ YES: Keep existing values (already in df)
     ✗ NO: df['DTI'] = 0
           LOG "DTI set to 0 (missing columns)"

Feature: score (Credit Score)
──────────────────────────────
  1. CHECK: Does 'score' column already exist?
     ✓ YES: Skip (feature already present)
     ✗ NO: Continue to step 2
  
  2. CHECK: Does 'Score' column exist?
     ✓ YES: df['score'] = df['Score']
            LOG "score set from Score"
            Continue to next feature
  
  3. CHECK: Does 'credit_bureau_score' column exist?
     ✓ YES: df['score'] = df['credit_bureau_score']
            LOG "score set from credit_bureau_score"
            Continue to next feature
  
  4. DEFAULT (no source found):
     df['score'] = 0
     LOG "score set to 0 (missing columns)"

OUTPUT: df with derived columns added/computed
```

---

### **3. Gaussian Copula VaR/ES: `simulate_credit_var()` - Detailed Logic**

```
INPUT: df, rho, sims, correlation_col, confidence
────────────────────────────────────────────────────

INITIALIZATION PHASE
────────────────────

STEP 1: Validate & Extract Arrays
───────────────────────────────════
  n = len(df)
  
  TRY:
    pd_array = df['PD'].astype(float).values
    lgd_array = df['LGD'].astype(float).values
    ead_array = df['EAD'].astype(float).values
  EXCEPT:
    RAISE ValueError("Missing required columns: PD, LGD, EAD")
  
  LOG: "Arrays extracted: n={n}"

STEP 2: Get Per-Loan Correlation
─────────────────────────────────
  IF correlation_col is provided AND correlation_col in df.columns:
    correlations = df[correlation_col].values
    LOG: "Using per-loan correlation column"
  ELSE:
    correlations = np.full(n, rho)  [Scalar rho for all loans]
    LOG: "Using scalar rho={rho} for all loans"

STEP 3: Clip for Numerical Stability
─────────────────────────────────────
  FOR each array:
    pd_array = np.clip(pd_array, 1e-6, 1 - 1e-6)
    lgd_array = np.clip(lgd_array, 0.0, 1.0)
    ead_array = np.clip(ead_array, 0.0, ∞)
    correlations = np.clip(correlations, 1e-6, 0.999999)
  
  LOG: "Clipping complete; arrays ready for simulation"

MONTE CARLO SIMULATION PHASE
─────────────────────────────

STEP 4: For Each Simulation i = 1 to sims
────────────────────────────────────────────

  4a. Draw Systematic Risk Factor
  ───────────────────────────────
      Z ~ N(0, 1)  [Single draw, shared across all loans]
      [Represents market-wide shock]
  
  4b. For Each Loan j = 1 to n
  ──────────────────────────────
      Z_j ~ N(0, 1)  [Idiosyncratic risk, loan-specific]
      ρ_j = correlations[j]  [Access per-loan correlation]
      
      Compute Conditional PD:
      ───────────────────────
        Φ^{-1}(PD_j) = norm.ppf(pd_array[j])  [Inverse normal]
        
        numerator = Φ^{-1}(PD_j) - √(ρ_j) * Z
        denominator = √(1 - ρ_j)
        
        z_conditional = numerator / denominator
        
        PD_conditional_j = Φ(z_conditional) = norm.cdf(z_conditional)
        [Conditional probability of default given systematic shock]
      
      Sample Default
      ──────────────
        u_j ~ U(0, 1)  [Uniform random draw]
        
        IF u_j < PD_conditional_j:
          default_j = 1  [Loan defaults]
        ELSE:
          default_j = 0  [Loan survives]
      
      Compute Loss Component:
      ───────────────────────
        loss_j = default_j * lgd_array[j] * ead_array[j]
  
  4c. Sum Portfolio Loss
  ──────────────────────
      total_loss_i = Σ(loss_j) for all j ∈ [1, n]
      
      TRY:
        losses.append(float(total_loss_i))
      EXCEPT:
        losses.append(0.0)
        LOG WARNING: "Loss computation failed for simulation {i}"
  
  4d. Log Progress
  ────────────────
      IF i % 100 == 0:
        LOG: "Simulation {i}: loss={total_loss_i}"
      
      IF i < 5:
        LOG: "Simulation {i}: defaults={default_array}"

STEP 5: Convert Losses to Array
────────────────────────────────
  losses = np.asarray(losses, dtype=float)
  shape: (sims,)
  
  LOG: "Simulation complete; N={len(losses)} loss samples"

RISK METRICS COMPUTATION PHASE
──────────────────────────────

STEP 6: Validate Confidence Level
──────────────────────────────────
  confidence = np.clip(confidence, 0.5, 0.9999)
  [Ensure within reasonable bounds]

STEP 7: Compute VaR
───────────────────
  var_percentile = confidence * 100.0
  [e.g., confidence=0.99 → 99th percentile]
  
  VaR = np.percentile(losses, var_percentile)
  [Value below which confidence% of losses fall]

STEP 8: Compute Expected Shortfall (ES)
────────────────────────────────────────
  tail_losses = losses[losses >= VaR]
  [All simulated losses at or above VaR threshold]
  
  IF tail_losses.size > 0:
    ES = np.mean(tail_losses)
    [Average of tail losses]
  ELSE:
    ES = VaR
    [Fallback if tail is empty (rare in large portfolios)]

STEP 9: Log Results
───────────────────
  LOG: "VaR@{confidence}: {VaR}, ES@{confidence}: {ES}"

OUTPUT: (VaR, ES, losses_array)
```

---

### **4. Portfolio Analysis: `/portfolio` Endpoint - Detailed Logic**

```
INPUT: file_path, sims, rho, confidence
──────────────────────────────────────────

STEP 1: Load & Validate CSV
──────────────────────────────
  TRY:
    df = pd.read_csv(file_path)
  EXCEPT FileNotFoundError:
    RAISE error: "File not found at {file_path}"
  EXCEPT pd.errors.EmptyDataError:
    RAISE error: "CSV is empty"
  EXCEPT:
    RAISE error: "Failed to parse CSV"
  
  LOG: "DataFrame loaded: {len(df)} rows, {len(df.columns)} columns"

STEP 2: Map Column Names
────────────────────────
  column_map = {
    "Loan" → "loan_amount",
    "Income" → "annual_income",
    "Score" → "credit_bureau_score",
    ...
  }
  
  FOR each (old_name, new_name) in column_map:
    IF old_name in df.columns AND new_name NOT in df.columns:
      df.rename(columns={old_name: new_name}, inplace=True)
      LOG: "Renamed {old_name} to {new_name}"
  
  └─ Proceed to STEP 3

STEP 3: Generate Features
─────────────────────────
  df = generate_features(df)
  [Calls feature_engineering.py logic from Section 2]
  
  Produces columns: income, DTI, score, loan_amount, ...
  LOG: "Features generated"

STEP 4: Select Feature Matrix
──────────────────────────────
  features = ["income", "DTI", "score"]
  X = df[features]
  
  LOG: "Feature matrix shape: {X.shape}"

STEP 5: Predict PD (with Clipping)
───────────────────────────────────
  CALL: predict_pd(model, X, feature_bounds)
  [Uses logic from Section 1]
  
  df["PD"] = returned_pd_series
  LOG: "PD predictions: mean={df['PD'].mean()}, std={df['PD'].std()}"

STEP 6: Handle LGD (Preserve User Values)
──────────────────────────────────────────
  provided_lgd = pd.to_numeric(df.get("LGD"), errors="coerce")
  [Convert to numeric; non-numeric → NaN]
  
  IF provided_lgd is not None:
    model_lgd = calculate_lgd(df)  [Get model fallback]
    
    df["LGD"] = provided_lgd.fillna(model_lgd)
    [Use provided LGD, fill NaN with model LGD]
    
    LOG: "LGD: Used provided values; filled {count} missing with model LGD"
  ELSE:
    df["LGD"] = calculate_lgd(df)
    LOG: "No LGD provided; used model LGD"
  
  FINAL: df["LGD"] = df["LGD"].clip(0.0, 1.0)
  [Ensure [0, 1] range]

STEP 7: Calculate EAD
─────────────────────
  df["EAD"] = calculate_ead(df)
  [Typically: Loan Amount or Credit Limit]
  
  LOG: "EAD: mean={df['EAD'].mean()}, total={df['EAD'].sum()}"

STEP 8: Calculate Per-Loan Expected Loss
──────────────────────────────────────────
  df["EL"] = df["PD"] * df["LGD"] * df["EAD"]
  
  LOG: "EL: mean={df['EL'].mean()}, total={df['EL'].sum()}"

STEP 9: Check for Per-Loan Correlation Override
─────────────────────────────────────────────────
  correlation_col = None
  
  FOR col in ["Correlation", "correlation", "correlation_col"]:
    IF col in df.columns:
      correlation_col = col
      BREAK
  
  IF correlation_col:
    LOG: "Using per-loan correlation from {correlation_col}"
  ELSE:
    LOG: "No per-loan correlation; using scalar rho={rho}"

STEP 10: Simulate Portfolio VaR/ES
─────────────────────────────────────
  CALL: simulate_credit_var(
    df=df,
    rho=rho,
    sims=int(sims),
    correlation_col=correlation_col,
    confidence=confidence
  )
  [Uses logic from Section 3]
  
  VaR, ES, losses = returned_values
  LOG: "Simulation complete: VaR={VaR}, ES={ES}"

STEP 11: Safe Float Conversion
───────────────────────────────
  FUNCTION safe_float(val):
    TRY:
      f = float(val)
      IF isnan(f) OR isinf(f):
        RETURN 0.0
      RETURN f
    EXCEPT:
      RETURN 0.0

STEP 12: Aggregate Results
───────────────────────────
  result = {
    "Total Exposure": safe_float(df["EAD"].sum()),
    "Expected Loss": safe_float(df["EL"].sum()),
    "VaR": safe_float(VaR),
    "ES": safe_float(ES)
  }

STEP 13: Return Response
────────────────────────
  RETURN result
  [JSON response sent to frontend]
  
  LOG: "Portfolio endpoint completed successfully"

OUTPUT: {Total Exposure, Expected Loss, VaR, ES}
```

---

### **5. Model Training: `train.py` - Detailed Logic**

```
INPUT: data/sample_data.csv
────────────────────────────

STEP 1: Load Data
─────────────────
  TRY:
    df = pd.read_csv("data/sample_data.csv")
  EXCEPT:
    LOG ERROR: "Failed to load training data"
    EXIT
  
  LOG: "Data loaded: {df.shape[0]} rows, {len(df.columns)} columns"

STEP 2: Create Labels (Default = 1, Non-default = 0)
───────────────────────────────────────────────────
  df["default"] = df["loan_status"].apply(
    lambda x: 1 if str(x).strip().lower() in ["charged off", "default"] else 0
  )
  
  unique, counts = np.unique(df["default"], return_counts=True)
  class_balance = dict(zip(unique, counts))
  
  LOG: "Class balance: {class_balance}"
  PRINT: "Class balance (default):", class_balance

STEP 3: Generate Features
─────────────────────────
  df = generate_features(df)
  [Calls feature_engineering.py logic from Section 2]
  
  Produces: income, DTI, score
  LOG: "Features generated"

STEP 4: Select Feature Matrix & Target
───────────────────────────────────────
  TRY 1: Use Excel model features (if all exist)
    excel_features = ["income", "DTI", "score"]
    IF all(f in df.columns for f in excel_features):
      features = excel_features
  
  EXCEPT: Use comprehensive feature set
    features = [
      "loan_amount", "interest_rate", "term", "customer_age",
      "annual_income", "monthly_income", "total_debt", "DTI",
      "credit_bureau_score", "number_of_open_accounts",
      "delinquencies_last_12m"
    ]
    [Filter to available columns in df]
  
  X = df[features]
  y = df["default"]
  
  LOG: "Features selected: {features}"

STEP 5: Compute Feature Bounds (for clipping in inference)
───────────────────────────────────────────────────────────
  feature_bounds = {}
  
  FOR each col in features:
    feature_bounds[col] = {
      "min": float(X[col].min()),
      "max": float(X[col].max())
    }
  
  LOG: "Feature bounds: {feature_bounds}"

STEP 6: Log Feature Statistics
───────────────────────────────
  PRINT: X.describe()
  [Mean, std, min, 25%, 50%, 75%, max for each feature]
  
  PRINT: X.dtypes
  [Data type of each feature]
  
  LOG: "Feature stats and dtypes logged"

STEP 7: Initialize Model
────────────────────────
  model_type = "logreg"  [or "xgb"]
  
  IF model_type == "logreg":
    model = LogisticRegression(max_iter=1000)
  ELSE:
    model = XGBClassifier()
  
  LOG: "Model type selected: {model_type}"

STEP 8: Fit Model
─────────────────
  TRY:
    model.fit(X, y)
  EXCEPT Exception as e:
    LOG ERROR: "Model training failed: {e}"
    EXIT
  
  LOG: "Model training complete"

STEP 9: Extract Sample Predictions
───────────────────────────────────
  probs = model.predict_proba(X)[:, 1]
  [Probability of default for each training sample]
  
  PRINT: "Sample predicted PDs:", probs[:20]
  LOG: "Sample PDs: {list(probs[:20])}"

STEP 10: Save Model Files
───────────────────────────
  joblib.dump(model, "models/saved/pd_model.pkl")
  LOG: "Model saved to models/saved/pd_model.pkl"
  
  bundle = {
    "model": model,
    "feature_bounds": feature_bounds,
    "feature_names": list(features)
  }
  
  joblib.dump(bundle, "models/saved/pd_bundle.pkl")
  LOG: "Model bundle saved to models/saved/pd_bundle.pkl"

OUTPUT: Two pickle files created with model and metadata
```

---

### **6. API Routing: Single Request Flow**

```
HTTP Request arrives at /score
│
├─ FastAPI parses JSON body
│  └─ Converts to Python dict
│
├─ Call score() function
│  │
│  ├─ Log: "Endpoint called with data: {data}"
│  │
│  ├─ Convert dict → DataFrame (1 row)
│  │
│  ├─ Call generate_features(df)
│  │  └─ Map columns, compute derived features
│  │
│  ├─ Select X = df[["income", "DTI", "score"]]
│  │
│  ├─ Call predict_pd(model, X, feature_bounds)
│  │  ├─ Validate numeric
│  │  ├─ Clip features
│  │  ├─ models.predict_proba(X)
│  │  └─ Return pd.Series([0.25])
│  │
│  ├─ df["PD"] = [0.25]
│  │
│  ├─ df["LGD"] = calculate_lgd(df)
│  │  └─ Return 0.45
│  │
│  ├─ df["EAD"] = calculate_ead(df)
│  │  └─ Return 50000
│  │
│  ├─ df["EL"] = 0.25 * 0.45 * 50000 = 5625
│  │
│  ├─ Call log_prediction(df.to_dict())
│  │  └─ Write to audit log
│  │
│  └─ Return df.to_dict()
│
└─ FastAPI serializes to JSON
   └─ HTTP 200 response sent

TIME: ~5-10ms total
```

---

## API Endpoints

### **1. POST `/score`**

**Purpose**: Score a single loan

**Request**:
```json
{
  "income": 75000,
  "DTI": 0.35,
  "score": 720,
  "loan_amount": 50000
}
```

**Response**:
```json
{
  "income": 75000,
  "DTI": 0.35,
  "score": 720,
  "loan_amount": 50000,
  "PD": 0.25,
  "LGD": 0.45,
  "EAD": 50000,
  "EL": 5625
}
```

### **2. POST `/portfolio`**

**Purpose**: Analyze full portfolio risk

**Query Parameters**:
- `file_path` (string): Path to CSV file with portfolio data
- `sims` (int): Number of simulations (default 20000)
- `rho` (float): Asset correlation (default 0.2)
- `confidence` (float): VaR confidence level (default 0.99)

**Response**:
```json
{
  "Total Exposure": 5000000,
  "Expected Loss": 150000,
  "VaR": 450000,
  "ES": 520000
}
```

**Input CSV Expected Columns**:
- `loan_amount` or `Loan`
- `Income` or `income`
- `DTI` or `score`
- `rating` or `Rating` (optional)
- `LGD` or `LDG` (optional - if provided, preserved in output)
- `correlation` or `Correlation` (optional - per-loan correlation override)

---

## Model Training Pipeline

### **To Retrain the Model**:

```bash
cd credit-risk-engine
python models/train.py
```

**What Happens**:
1. Loads `data/sample_data.csv`
2. Labels defaults: 1 if loan_status ∈ {"Charged Off", "Default"}, else 0
3. Generates features (income, DTI, score)
4. Computes feature bounds
5. Trains LogisticRegression
6. Saves model bundle to `models/saved/pd_bundle.pkl`

**Output Files**:
- `models/saved/pd_model.pkl`: Just the model
- `models/saved/pd_bundle.pkl`: Model + {"feature_bounds": {...}, "feature_names": [...]}
- `train_debug.log`: Detailed training logs

**Important**: Retraining updates feature bounds; API automatically uses new bounds for clipping

---

## Risk Simulation Engine

### **Key Parameters Explained**

| Parameter | Range | Effect |
|-----------|-------|--------|
| `sims` | 1000-100000 | More sims = more accurate estimates, slower |
| `rho` | 0.01-0.95 | Higher = more systematic risk = fatter tail = higher VaR |
| `confidence` | 0.90-0.9999 | Higher conf = higher percentile = higher VaR |

### **Typical Outputs**

For a portfolio of 100 loans, each $1M, PD ~0.05:
- Expected Loss ≈ $2.25M (100 × 0.05 × 0.45 × 1M)
- VaR (99%) ≈ $15-20M (depends on correlation)
- ES (99%) ≈ $18-25M (always ≥ VaR)

---

## Feature Engineering

### **Required Input Columns**

The API tolerates flexible column naming:

| Logical Feature | Accepted Column Names |
|---|---|
| Loan Amount | `Loan`, `loan_amount`, `loan_amnt`, `Loan Amount` |
| Annual Income | `Income`, `annual_income`, `Annual Income` |
| Credit Score | `Score`, `credit_bureau_score`, `score` |
| DTI | `DTI`, `Debt-to-Income` |
| Recovery/LGD | `LGD`, `LDG`, `Recoveries` |
| EAD | `EAD` |
| Correlation | `Correlation`, `correlation`, `correlation_col` |
| Rating | `Rating`, `rating` |

**Example Input CSV**:
```csv
Rating,Loan,Income,Score,DTI,LGD
A,250000,85000,750,0.35,0.40
B,150000,60000,680,0.45,0.45
C,100000,50000,620,0.50,0.50
```

---

## Error Handling & Logging

### **Try-Catch Hierarchy**

1. **Feature Generation**: If columns missing, default to 0
2. **Model Prediction**: If data non-numeric, raise ValueError with row details
3. **Feature Clipping**: Log warning if clipping occurs
4. **Risk Simulation**: Validate numeric ranges; fail if out of bounds after clipping
5. **API Response**: Catch JSON errors; return error message with response text

### **Logging Levels**

- `INFO`: Normal flow (features generated, model loaded, predictions made)
- `WARNING`: Non-critical issues (clipping occurred, missing optional columns)
- `ERROR`: Critical failures (model not found, invalid input, calculation failure)

### **Log Files**

- `api_debug.log`: API request/response logs
- `train_debug.log`: Model training logs
- `risk_debug.log`: Simulation logs
- `feature_engineering_debug.log`: Feature generation logs

---

## Running the Backend

### **1. Start the API Server**

```bash
cd credit-risk-engine
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Output**:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

### **2. Test Endpoints** (via curl or Postman)

```bash
# Single loan scoring
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{"income": 75000, "DTI": 0.35, "score": 720}'

# Portfolio analysis
curl -X POST "http://localhost:8000/portfolio?file_path=temp.csv&sims=12000&rho=0.20&confidence=0.99"
```

### **3. Run Dashboard** (separate terminal)

```bash
cd credit-risk-engine
streamlit run dashboard/app.py
```

---

## Key Design Decisions

### **1. Feature Clipping for Robustness**

**Problem**: Model trained on income 40k-120k; portfolio has income 1.2M → model saturates (PD → 1.0)

**Solution**: Clip features to training bounds before prediction
- Prevents extrapolation beyond training regime
- Logged as warnings for transparency
- Stored in model bundle for automatic use

### **2. LGD Preservation Strategy**

**Problem**: User provides LGD values; model should not override real market data

**Solution**:
- Accept user-provided LGD if numeric and non-null
- Backfill missing LGD with model LGD (0.45)
- Never force model LGD on existing data

**Code**:
```python
provided_lgd = pd.to_numeric(df.get("LGD"), errors="coerce")
df["LGD"] = provided_lgd.fillna(model_lgd)
```

### **3. Gaussian Copula for Portfolio Risk**

**Why not simple variance calculation?**
- Captures tail correlation (defaults cluster in crises)
- Flexible per-loan correlation
- Industry standard for credit risk (Basel III)

**Why clipping instead of hard constraints?**
- Smooth degradation (no discontinuities)
- Preserves information about out-of-bounds values
- Matches real model behavior

### **4. Flexible Column Naming**

**Why map columns?**
- Different data sources use different conventions
- Reduces friction for users
- Dashboard can display multiple naming conventions

### **5. Bundle vs. Bare Model**

**Model Bundle** includes:
- `model`: The fitted classifier
- `feature_bounds`: Min/max for each feature
- `feature_names`: List of expected features

**Benefits**:
- Single file (no separate bounds file)
- Self-documenting (contains all metadata)
- Versioning easier (bounds track with model)

---

## Performance Considerations

### **Simulation Speed**

- **10k simulations, 100 loans**: ~2-5 seconds
- **50k simulations, 1000 loans**: ~30-60 seconds
- Bottleneck: Monte Carlo loop (sequential per simulation)

**Optimization**: Use NumPy vectorization; avoid Python loops where possible

### **Model Prediction Speed**

- **Single loan**: ~1ms
- **10k loans**: ~50-100ms
- Bottleneck: Feature clipping loop (counts non-clipped values)

**Optimization**: Could vectorize clipping with NumPy boolean indexing

### **Memory Usage**

- **10k loans in memory**: ~5-10MB (DataFrame)
- **50k simulations stored**: ~10MB (float array)
- **Total API memory**: ~100-200MB (including model + working data)

---

## Troubleshooting

### **Issue: "Model file does not exist"**
- Run `python models/train.py` to train and save model
- Check `models/saved/` directory exists

### **Issue: All PD predictions = 1.0**
- Features are out-of-distribution (too far from training data)
- Check feature bounds in logs
- May need to retrain on wider range

### **Issue: VaR = ES**
- Normal if losses concentrated (few distinct tail values)
- Increase simulations for smoother estimate
- Check for portfolio size (too small = sparse tail)

### **Issue: "Non-numeric feature values in rows"**
- Check CSV for non-numeric data (text, #N/A, blank cells)
- Use feature preprocessing before upload
- Generate_features defaults missing to 0

---

## Next Steps for Enhancement

1. **Parallel simulation**: Use multiprocessing for faster VaR/ES
2. **Stress scenarios**: Add deterministic scenarios (e.g., +100bps rates)
3. **Model monitoring**: Drift detection on prediction distribution
4. **Sensitivity analysis**: Compute Greeks (dVaR/dRho, dVaR/dConfidence)
5. **Backtesting**: Compare 1-day-ahead predictions to realized defaults
6. **Data validation**: JSON schema for input CSV structure

