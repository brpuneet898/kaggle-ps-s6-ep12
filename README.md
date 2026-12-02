# Kaggle Playground Series S6E12 — Predicting Employee Attrition

## Goal
Predict employee attrition. For each employee in the test set, predict the **probability** (continuous, 0–1) of attrition — not a Yes/No label.

## Dataset
The train and test data were inspired by the *Employee Attrition & HR Analytics 2026* dataset. Feature distributions are close to, but not exactly the same as, the original.

Files in [data/](data/):

| File | Description |
|---|---|
| `train.csv` | Training set (699,689 rows) with `attrition` (Yes/No) as the target |
| `test.csv` | Test set (299,867 rows); predict probability of `attrition` |
| `sample_submission.csv` | Sample submission in the correct format |

### Columns
- **ID**: `id`
- **Numeric**: `age`, `job_level`, `monthly_income`, `stock_option_level`, `salary_hike_pct`, `years_at_company`, `total_working_years`, `years_since_promotion`, `num_prior_companies`, `commute_minutes`, `overtime_hours_per_week`, `business_travel_days_per_year`, `training_hours`, `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `performance_rating`, `last_review_score`, `perceived_ai_job_risk`
- **Categorical**: `gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`, `uses_ai_tools_at_work` (boolean)
- **Target** (train only): `attrition` (`Yes` / `No`)

## Evaluation
Submissions are evaluated on the **area under the ROC curve (AUC)** between the predicted probability and the observed target.

## Submission File
For each `id` in the test set, predict a probability for `attrition`. The file must have a header and this format:

```
id,attrition
699689,0.4
699690,0.2
699691,0.5
etc.
```
