"""Employee attrition (Kaggle PS S6E12): EDA summary, feature engineering,
Optuna-tuned LightGBM + logistic regression blend, 5-fold CV, submission csv.

Run from project root:  python scripts/script1.py
Optional:               python scripts/script1.py --trials 30 --quick
Needs: pandas numpy scikit-learn lightgbm optuna  (lightgbm 4.5.0 works; 4.7.0 crashed on my setup)
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, optuna
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=25)
ap.add_argument("--quick", action="store_true", help="subsample for a fast smoke test")
args = ap.parse_args()

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# ---------------- load + EDA ----------------
train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
if args.quick:
    train = train.sample(60000, random_state=SEED).reset_index(drop=True)
y = (train.attrition == "Yes").astype(int).values
print(f"train {train.shape}, test {test.shape}, missing {train.isna().sum().sum()}/{test.isna().sum().sum()}")
print(f"attrition rate: {y.mean():.4f}")
num_cols = train.select_dtypes("number").columns.drop("id")
print("Correlation with target (top):")
print(train[num_cols].corrwith(pd.Series(y)).sort_values(key=abs, ascending=False).head(10).round(3).to_string())
print("Attrition rate by work_mode:\n", train.groupby("work_mode").attrition.apply(lambda s: (s == "Yes").mean()).round(3).to_string())

# ---------------- features ----------------
def fe(df):
    X = df.drop(columns=["id", "attrition"], errors="ignore").copy()
    X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(int)
    X["burnout_minus_engagement"] = X.burnout_score - X.engagement_score
    X["burnout_minus_support"] = X.burnout_score - X.manager_support_score
    X["wellbeing_mean"] = (X.engagement_score + X.manager_support_score + X.work_life_balance_score - X.burnout_score) / 4
    X["engagement_x_support"] = X.engagement_score * X.manager_support_score
    X["overtime_x_burnout"] = X.overtime_hours_per_week * X.burnout_score
    X["overtime_plus_commute"] = X.overtime_hours_per_week + X.commute_minutes / 30
    X["income_per_level"] = X.monthly_income / X.job_level.clip(lower=1)
    X["income_per_year_exp"] = X.monthly_income / (X.total_working_years + 1)
    X["tenure_ratio"] = X.years_at_company / (X.total_working_years + 1)
    X["promo_ratio"] = X.years_since_promotion / (X.years_at_company + 1)
    X["hike_x_perf"] = X.salary_hike_pct * X.performance_rating
    X["review_minus_perf"] = X.last_review_score - X.performance_rating
    X["prior_cos_per_year"] = X.num_prior_companies / (X.total_working_years + 1)
    X["role_dept"] = X.job_role + "|" + X.department
    return X

CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "role_dept"]
full = pd.concat([fe(train), fe(test)], ignore_index=True)
for c in CATS:
    full[c] = full[c].astype("category")
X, Xte = full.iloc[: len(train)].reset_index(drop=True), full.iloc[len(train):].reset_index(drop=True)
print("features:", X.shape[1])

# ---------------- tune LightGBM (Optuna on a hold-out split) ----------------
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

def objective(trial):
    p = dict(
        objective="binary", metric="auc", verbosity=-1, n_jobs=-1, random_state=SEED,
        learning_rate=0.05,
        num_leaves=trial.suggest_int("num_leaves", 4, 64, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 20, 500, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
        lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
        lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
        cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True),
        cat_l2=trial.suggest_float("cat_l2", 1, 100, log=True),
        min_data_per_group=trial.suggest_int("min_data_per_group", 50, 1000, log=True),
    )
    m = lgb.train(p, lgb.Dataset(Xa, ya), 3000, valid_sets=[lgb.Dataset(Xb, yb)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    trial.set_user_attr("n", m.best_iteration)
    return m.best_score["valid_0"]["auc"]

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=args.trials)
print(f"best tuned holdout AUC {study.best_value:.5f}  params {study.best_params}")
best = dict(objective="binary", metric="auc", verbosity=-1, n_jobs=-1, learning_rate=0.03,
            bagging_freq=1, **study.best_params)

# ---------------- 5-fold CV: LGBM + logistic regression ----------------
num_feats = [c for c in X.columns if c not in CATS]
def lin_matrix(df, ref):
    cats = pd.get_dummies(df[[c for c in CATS if c != "role_dept"]].astype(str), dtype=float)
    return pd.concat([df[num_feats].reset_index(drop=True), cats.reset_index(drop=True)], axis=1)
Lall = lin_matrix(pd.concat([X, Xte], ignore_index=True), None)
L, Lte = Lall.iloc[: len(X)].values, Lall.iloc[len(X):].values

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof_g, oof_l = np.zeros(len(X)), np.zeros(len(X))
te_g, te_l = np.zeros(len(Xte)), np.zeros(len(Xte))
for k, (tr, va) in enumerate(skf.split(X, y)):
    p = dict(best, random_state=SEED + k)
    m = lgb.train(p, lgb.Dataset(X.iloc[tr], y[tr]), 5000, valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    oof_g[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    te_g += m.predict(Xte, num_iteration=m.best_iteration) / 5
    sc = StandardScaler().fit(L[tr])
    lr = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(L[tr]), y[tr])
    oof_l[va] = lr.predict_proba(sc.transform(L[va]))[:, 1]
    te_l += lr.predict_proba(sc.transform(Lte))[:, 1] / 5
    print(f"fold {k}: lgbm {roc_auc_score(y[va], oof_g[va]):.5f}  logreg {roc_auc_score(y[va], oof_l[va]):.5f}")

print(f"OOF AUC  lgbm {roc_auc_score(y, oof_g):.5f}  logreg {roc_auc_score(y, oof_l):.5f}")
from scipy.stats import rankdata
r = lambda a: rankdata(a) / len(a)
best_w, best_s = 1.0, roc_auc_score(y, oof_g)
for w in np.linspace(0, 1, 21):
    s = roc_auc_score(y, w * r(oof_g) + (1 - w) * r(oof_l))
    if s > best_s: best_w, best_s = w, s
print(f"blend weight (lgbm) {best_w:.2f} -> OOF AUC {best_s:.5f}")
pred = best_w * r(te_g) + (1 - best_w) * r(te_l)   # rank-average, in [0,1]

# ---------------- submission ----------------
out = ROOT / "submission-csvs" / ("submission1_quick.csv" if args.quick else "submission1.csv")
out.parent.mkdir(exist_ok=True)
pd.DataFrame({"id": test["id"], "attrition": pred}).to_csv(out, index=False)
print("saved", out)


# train (699689, 29), test (299867, 28), missing 0/0
# attrition rate: 0.1779
# Correlation with target (top):
# engagement_score          -0.379
# burnout_score              0.377
# manager_support_score     -0.290
# work_life_balance_score   -0.250
# overtime_hours_per_week    0.241
# performance_rating        -0.190
# salary_hike_pct           -0.169
# years_since_promotion      0.122
# perceived_ai_job_risk      0.106
# commute_minutes            0.102
# Attrition rate by work_mode:
#  work_mode
# Hybrid    0.171
# Onsite    0.238
# Remote    0.113
# features: 41
# best tuned holdout AUC 0.83625  params {'num_leaves': 5, 'min_child_samples': 425, 'feature_fraction': 0.43261813717739855, 'bagging_fraction': 0.8765848495996278, 'lambda_l1': 4.974844128852933, 'lambda_l2': 0.004520175822893162, 'cat_smooth': 3.5994099048639923, 'cat_l2': 2.510031750638425, 'min_data_per_group': 770}
# fold 0: lgbm 0.83595  logreg 0.83144
# fold 1: lgbm 0.83648  logreg 0.83169
# fold 2: lgbm 0.83505  logreg 0.83049
# fold 3: lgbm 0.83665  logreg 0.83182
# fold 4: lgbm 0.83568  logreg 0.83101
# OOF AUC  lgbm 0.83596  logreg 0.83129
# blend weight (lgbm) 1.00 -> OOF AUC 0.83596

## Kaggle Score - 0.83724