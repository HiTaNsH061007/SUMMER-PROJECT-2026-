# Airline Loyalty Intelligence: Soft Churn Prediction & Behavioral Segmentation

> **A statistical framework for detecting pre-departure flight risk in airline loyalty programs — before a customer books their last flight.**

---

## Overview

In commercial aviation, the cost of re-acquiring a lapsed customer routinely exceeds the cost of retaining one. Yet most retention programs react only after disengagement has already compounded — when the signal-to-noise ratio for intervention has collapsed.

This project operationalizes a different posture: **identify the behavioral precursors of defection, score every customer on a continuous probability scale, and deliver ranked intervention lists to the marketing team before the customer is gone.**

We define this state as **"Soft Churn"** — a sustained collapse in booking activity over a defined observation window — rather than relying on an explicit account-cancellation event that most loyalty members never trigger. The result is a full-coverage customer intelligence system built on **16,737 unique loyalty profiles**, producing four actionable marketing segments with zero records discarded.

---

## Architecture & Pipeline Workflow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    RAW LOYALTY DATABASE (16,737 profiles)           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 1 — PREPROCESSING & TEMPORAL BOUNDARY ENGINEERING           │
│                                                                     │
│   ┌─────────────────────┐        ┌──────────────────────────────┐  │
│   │  FEATURE WINDOW     │        │  LABEL WINDOW                │  │
│   │  Jan 2017 → Jun 2018│        │  Jul 2018 → Dec 2018         │  │
│   │  (Historical Inputs)│        │  (Churn Target Derivation)   │  │
│   └──────────┬──────────┘        └──────────────┬───────────────┘  │
│              │                                  │                   │
│              ▼                                  ▼                   │
│   VIF Multicollinearity    Missing Value   Binary Churn Label       │
│   Scrub (Points/Distance)  Mean Imputation Assigned Per Customer    │
│   → Keep: Total Flights    (Salary Column) (1 = Churned, 0 = Not)  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 2 — PREDICTIVE RISK ENGINE                                   │
│                                                                     │
│   Class Imbalance Correction         Probabilistic Scoring         │
│   ┌──────────────────────────┐       ┌───────────────────────────┐ │
│   │ SMOTE                    │       │ Random Forest Classifier   │ │
│   │ Synthetic Minority       │──────▶│ predict_proba()           │ │
│   │ Oversampling → 50/50     │       │ Output: Decimal Risk Score │ │
│   └──────────────────────────┘       │ e.g. 0.84 = 84% risk      │ │
│                                      └───────────────────────────┘ │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  PHASE 3 — UNSUPERVISED BEHAVIORAL SEGMENTATION                     │
│                                                                     │
│   Feature Scaling            K-Means Clustering (k=3)              │
│   ┌──────────────────────┐   ┌─────────────────────────────────┐   │
│   │ StandardScaler       │   │ Elbow Method (WCSS)             │   │
│   │ Salary               │──▶│ Silhouette Score Validation     │   │
│   │ Total Flights        │   │ 3 Organic Segments Resolved     │   │
│   │ Churn_Risk_Proba     │   └─────────────────────────────────┘   │
│   └──────────────────────┘                                         │
│                                                                     │
│   Cold-Start Handler (2,764 new enrollments)                       │
│   ┌─────────────────────────────────────────────────────────────┐  │
│   │ Rule-Based Fallback: Joined after Jul 2018 → Risk = 0.0     │  │
│   │ Appended as Segment 4: "New Enrollments"                    │  │
│   │ Total Coverage: 16,737 / 16,737 profiles (100%)             │  │
│   └─────────────────────────────────────────────────────────────┘  │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  OUTPUT — STREAMLIT EXECUTIVE DASHBOARD (app.py)                   │
│  Segment Breakdown · Risk vs Volume Scatter · Urgent Action Table  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Phase-by-Phase Technical Detail

### Phase 1 — Preprocessing & The Time-Wall

The single most consequential engineering decision in a temporal prediction problem is **preventing data leakage** — the condition where a model inadvertently learns from information that would not have been available at the time of scoring.

To enforce a hard boundary, we constructed a **"Time-Wall"** at **June 2018**:

- **Feature aggregation window:** January 2017 → June 2018. All input variables — flight volumes, points accrued, loyalty tier, salary — were calculated exclusively from records within this past-behavior window.
- **Label derivation window:** July 2018 → December 2018. A customer was assigned a churn label of `1` if and only if their recorded booking activity dropped to zero across this six-month forward window.

This ensures the model learns to detect present-state signatures that *predict* future disengagement — not correlate with it after the fact.

**Additional preprocessing decisions:**

- **VIF Multicollinearity Analysis:** Distance flown and points-balance columns exhibited high Variance Inflation Factors, indicating redundancy with `Total Flights`. These columns were removed. `Total Flights` was retained as the master volume feature, carrying the highest predictive density per unit of model complexity.
- **Mean Imputation (Salary):** A subset of salary records were missing. Rather than excluding those rows — which would reduce coverage and potentially introduce selection bias against lower-income customer segments — we applied mean imputation to preserve the full 16,737-record corpus.

---

### Phase 2 — The Predictive Risk Engine

**Class Imbalance Correction (SMOTE)**

In a retention-focused dataset, churners are structurally underrepresented relative to retained customers. A classifier trained on imbalanced data will develop a systematic bias toward predicting the majority class, producing high accuracy but poor sensitivity to the defectors we need to find.

We applied **SMOTE (Synthetic Minority Over-sampling Technique)** to the training set, generating synthetic minority-class observations until the class ratio reached **50:50**. This forces the classifier to learn the explicit feature signatures of exit behavior rather than defaulting to the statistical prior.

**Random Forest & Probabilistic Scoring**

We trained a **Random Forest Classifier** ensemble, but deliberately stepped back from binary output. Rather than a hard `predict()` call that forces a `0` or `1` decision, we used `predict_proba()` — extracting the raw vote distribution across the forest's decision trees.

The result is a **continuous churn risk score between 0.0 and 1.0** for every customer. A score of `0.84` communicates something materially different from `0.52` even though both round to "churner" under a 0.5 threshold. These granular scores become the primary segmentation input and the ranking variable for the Urgent Action table.

---

### Phase 3 — Unsupervised Behavioral Segmentation

**Feature Normalization**

K-Means clustering operates on Euclidean distance. Without normalization, salary figures (ranging into the hundreds of thousands) would mathematically overwhelm the churn probability feature (bounded between 0.0 and 1.0), rendering the probability dimension statistically invisible.

We applied `StandardScaler` across the three clustering inputs — **Salary**, **Total Flights**, and **Churn_Risk_Probability** — before fitting the cluster model, ensuring each dimension contributes proportionally to the segment geometry.

**Optimal k Selection**

Rather than selecting `k` by intuition, we validated the cluster count using two independent methods:

- **Elbow Method (WCSS):** Plotted Within-Cluster Sum of Squares against k. The curve inflection at `k=3` indicated the point of diminishing returns on intra-cluster tightness.
- **Silhouette Score:** Measured how well-separated each cluster was from its neighbors. Scores across candidate values of k confirmed `k=3` as the configuration with the strongest inter-cluster discrimination.

**Cold-Start Reintegration**

**2,764 customers** had enrolled in the loyalty program *after* July 2018 — after our label window opened. These customers had no historical flight record to be processed through the Random Forest and could not be scored.

Rather than excluding them and delivering incomplete coverage, we built a **rule-based fallback** that:

1. Identified all enrollments with a join date after July 2018.
2. Assigned a baseline churn risk of `0.0` (no behavioral evidence of risk).
3. Tagged them as **Segment 4: "New Enrollments"**.
4. Appended them to the final output dataset.

Final coverage: **16,737 of 16,737 profiles (100%).**

---

## The 4 Core Business Target Groups

| # | Segment Name | Behavioral Profile | Churn Risk Range | Primary Signal | Recommended Action |
|---|---|---|---|---|---|
| 1 | **Consistent VIPs** | High booking volume, top-tier card (Aurora/Nova), long tenure | **< 15%** | Sustained flight frequency; strong redemption activity | Retention rewards, early access, tier-lock benefits |
| 2 | **Occasional Travelers** | Seasonal flyers; moderate engagement; stable but low frequency | **30% – 60%** | Clustered booking patterns (holidays, summer); sporadic gaps | Targeted re-engagement pre-season; personalized route alerts |
| 3 | **Dormant / High Risk** | Previously active; sharp, recent booking volume collapse | **> 70%** | Transaction velocity drop; points not redeemed; route sensitivity | Immediate outreach; competitor win-back offers; route availability survey |
| 4 | **New Enrollments** | Joined after Jul 2018; no flight history in observation window | **0% (baseline)** | Cold-start; insufficient behavioral data for model scoring | Onboarding sequence; first-flight incentive; segment migration tracking |

> **Key Insight:** Salary stratum does not insulate customers from Segment 3. High-income profiles in the Dormant tier exhibited the same exit velocity as mid-income counterparts — pointing to **route availability and competitor pricing** as the primary defection drivers, not financial sensitivity.

---

## Executive Dashboard (`app.py`)

The Streamlit dashboard connects the statistical output directly to operational marketing stakeholders (CMO/CFO level) without requiring them to interact with raw model outputs.

**Dashboard features:**

- **Data Pipeline Status Banner** — Validates that all 16,737 unique profiles have been processed and assigned a segment. Surfaces any row-count discrepancies at load time.
- **Loyalty Card Distribution (Donut Charts)** — Side-by-side interactive Plotly charts showing the breakdown of card tiers (Star, Nova, Aurora) within each of the four segments. Renders segment-level composition at a glance.
- **Risk vs. Volume Scatter Plot** — Interactive plot with `Churn_Risk_Probability` on the Y-axis and `Total Flights` on the X-axis, colored by segment. Identifies outliers: high-volume customers who have entered the risk zone.
- **Urgent Action Table** — Filterable, editable table surfacing only customers with a churn risk score above **0.70**, ranked by descending risk. The marketing team's primary intervention queue.

---

## Running Locally

**1. Clone the repository and install dependencies**

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
```

**2. Required packages (if installing manually)**

```bash
pip install pandas numpy scikit-learn imbalanced-learn streamlit plotly
```

**3. Run the preprocessing and modeling pipeline**

```bash
python pipeline.py
```

This will generate the scored and segmented output file (`customer_segments.csv`) required by the dashboard.

**4. Launch the executive dashboard**

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

---

## Project Structure

```
├── app.py                    # Streamlit executive dashboard
├── pipeline.py               # End-to-end preprocessing, modeling, segmentation
├── requirements.txt          # Python dependencies
├── data/
│   └── loyalty_raw.csv       # Source dataset (16,737 records)
├── outputs/
│   └── customer_segments.csv # Final scored + segmented output
└── docs/
    └── methodology.pdf       # Full technical methodology (see below)
```

---


## Technical Stack

| Component | Tool | Version |
|---|---|---|
| Data Manipulation | `pandas`, `numpy` | — |
| ML & Preprocessing | `scikit-learn` | — |
| Class Balancing | `imbalanced-learn` (SMOTE) | — |
| Dashboard & Visualization | `streamlit`, `plotly` | — |
| Language | Python | 3.9+ |

---

*Built on statistical rigor, not on buzzwords.*
