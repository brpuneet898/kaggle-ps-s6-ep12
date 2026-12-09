"""Employee attrition (Kaggle PS S6E12) - script2.

Changes vs script1 (script1: CV 0.83596, LB 0.83724):
  * Experiments showed the signal is almost additive (depth-2 trees already reach ~0.835), so
    the ceiling is ~0.836-0.84. Gains come from variance reduction + model diversity, not depth.
  * Richer features (risk score, nonlinear transforms, frequency encodings).
  * Diverse models: LightGBM (tuned, 3 seeds), CatBoost, XGBoost, spline logistic regression.
  * Same 5 folds for every model, OOF predictions -> non-negative blend weights on ranks.
Run from project root:  python scripts/script2.py
Options: --trials 20 (Optuna trials for LightGBM), --quick (small smoke test)
Output : submission-csvs/submission2.csv
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb, optuna
from scipy.optimize import nnls
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None
try:
    import xgboost as xgb
except ImportError:
    xgb = None

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
SEED, NF = 42, 5

train = pd.read_csv(ROOT / "data" / "train.csv")
test = pd.read_csv(ROOT / "data" / "test.csv")
if args.quick:
    train = train.sample(40000, random_state=SEED).reset_index(drop=True)
    test = test.head(5000)
y = (train.attrition == "Yes").astype(int).values
print(f"train {train.shape} test {test.shape} rate {y.mean():.4f} | catboost={CatBoostClassifier is not None} xgboost={xgb is not None}")

# ---------------- features ----------------
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "role_dept"]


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

    def z(c):  # z-score using this frame's own stats (label-free)
        return (X[c] - X[c].mean()) / X[c].std()

    # hand-made risk score following the strongest univariate directions
    X["risk_linear"] = (z("burnout_score") - z("engagement_score") - z("manager_support_score")
                        - z("work_life_balance_score") + z("overtime_hours_per_week")
                        - z("salary_hike_pct") + z("years_since_promotion") + z("commute_minutes")
                        + z("perceived_ai_job_risk") - z("performance_rating"))
    X["log_income"] = np.log1p(X.monthly_income)
    X["log_since_promo"] = np.log1p(X.years_since_promotion)
    X["burnout_sq"] = X.burnout_score ** 2
    X["engagement_sq"] = X.engagement_score ** 2
    X["overtime_sq"] = X.overtime_hours_per_week ** 2
    X["mode_overtime"] = X.work_mode.map({"Onsite": 1, "Hybrid": 0, "Remote": -1}) * X.overtime_hours_per_week
    X["role_dept"] = X.job_role + "|" + X.department
    return X


full = pd.concat([fe(train), fe(test)], ignore_index=True)
for c in ["job_role", "role_dept"]:  # frequency encoding (label-free)
    full[c + "_freq"] = full[c].map(full[c].value_counts(normalize=True))
X_all = full.copy()
for c in CATS:
    X_all[c] = X_all[c].astype("category")
X, Xte = X_all.iloc[: len(train)].reset_index(drop=True), X_all.iloc[len(train):].reset_index(drop=True)
print("features:", X.shape[1])

# ---------------- LightGBM tuning ----------------
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def objective(trial):
    p = dict(objective="binary", metric="auc", verbosity=-1, n_jobs=-1, random_state=SEED, learning_rate=0.05,
             num_leaves=trial.suggest_int("num_leaves", 3, 16),
             min_child_samples=trial.suggest_int("min_child_samples", 100, 1000, log=True),
             feature_fraction=trial.suggest_float("feature_fraction", 0.2, 0.8),
             bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0), bagging_freq=1,
             lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
             lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
             cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True),
             cat_l2=trial.suggest_float("cat_l2", 1, 100, log=True),
             min_data_per_group=trial.suggest_int("min_data_per_group", 100, 2000, log=True))
    m = lgb.train(p, lgb.Dataset(Xa, ya), 4000, valid_sets=[lgb.Dataset(Xb, yb)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.best_score["valid_0"]["auc"]


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
# warm start with the best params found in script1
study.enqueue_trial({"num_leaves": 5, "min_child_samples": 425, "feature_fraction": 0.43, "bagging_fraction": 0.88,
                     "lambda_l1": 4.97, "lambda_l2": 0.0045, "cat_smooth": 3.6, "cat_l2": 2.5, "min_data_per_group": 770})
study.optimize(objective, n_trials=args.trials)
print(f"LGBM tuned hold-out AUC {study.best_value:.5f}  {study.best_params}")
LGB_P = dict(objective="binary", metric="auc", verbosity=-1, n_jobs=-1, learning_rate=0.02, bagging_freq=1,
             **study.best_params)


# ---------------- model runners: each returns (val preds, test preds) for one fold ----------------
def run_lgb(tr, va):
    pv, pt = 0, 0
    for s in range(3):  # 3 seeds
        m = lgb.train(dict(LGB_P, random_state=SEED + s), lgb.Dataset(X.iloc[tr], y[tr]), 8000,
                      valid_sets=[lgb.Dataset(X.iloc[va], y[va])], callbacks=[lgb.early_stopping(200, verbose=False)])
        pv = pv + m.predict(X.iloc[va], num_iteration=m.best_iteration) / 3
        pt = pt + m.predict(Xte, num_iteration=m.best_iteration) / 3
    return pv, pt


CAT_IDX = [X.columns.get_loc(c) for c in CATS]
Xc, Xtec = X.copy(), Xte.copy()
for c in CATS:
    Xc[c] = Xc[c].astype(str)
    Xtec[c] = Xtec[c].astype(str)


def run_cat(tr, va):
    m = CatBoostClassifier(iterations=300 if args.quick else 3000, learning_rate=0.05, depth=5, l2_leaf_reg=5,
                           eval_metric="AUC", od_type="Iter", od_wait=150, random_seed=SEED, verbose=0,
                           cat_features=CAT_IDX)
    m.fit(Xc.iloc[tr], y[tr], eval_set=(Xc.iloc[va], y[va]), use_best_model=True)
    return m.predict_proba(Xc.iloc[va])[:, 1], m.predict_proba(Xtec)[:, 1]


def run_xgb(tr, va):
    p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_cat_to_onehot=1,
             learning_rate=0.03, max_depth=3, min_child_weight=50, subsample=0.8, colsample_bytree=0.6,
             reg_lambda=10, seed=SEED, nthread=-1)
    dtr = xgb.DMatrix(X.iloc[tr], y[tr], enable_categorical=True)
    dva = xgb.DMatrix(X.iloc[va], y[va], enable_categorical=True)
    m = xgb.train(p, dtr, 6000, evals=[(dva, "va")], early_stopping_rounds=200, verbose_eval=False)
    r = (0, m.best_iteration + 1)
    return m.predict(dva, iteration_range=r), m.predict(xgb.DMatrix(Xte, enable_categorical=True), iteration_range=r)


num_feats = [c for c in X.columns if c not in CATS]
spl_cols = [c for c in num_feats if X[c].nunique() > 10 and not c.endswith(("_sq", "_freq"))]
ohe_cols = [c for c in CATS if c != "role_dept"] + ["job_level", "performance_rating", "stock_option_level"]


def run_spline(tr, va):
    ct = ColumnTransformer([("s", SplineTransformer(n_knots=8, degree=3, knots="quantile"), spl_cols),
                            ("o", OneHotEncoder(handle_unknown="ignore"), ohe_cols)])
    A = ct.fit_transform(X.iloc[tr])
    lr = LogisticRegression(C=0.2, max_iter=300).fit(A, y[tr])
    return lr.decision_function(ct.transform(X.iloc[va])), lr.decision_function(ct.transform(Xte))


runners = {"lgb": run_lgb, "spline_lr": run_spline}
if CatBoostClassifier:
    runners["cat"] = run_cat
if xgb:
    runners["xgb"] = run_xgb

# ---------------- 5-fold CV ----------------
skf = StratifiedKFold(NF, shuffle=True, random_state=SEED)
oof = {k: np.zeros(len(X)) for k in runners}
tep = {k: np.zeros(len(Xte)) for k in runners}
for f, (tr, va) in enumerate(skf.split(X, y)):
    for k, fn in runners.items():
        pv, pt = fn(tr, va)
        oof[k][va] = pv
        tep[k] += pt / NF
        print(f"fold {f} {k:10s} AUC {roc_auc_score(y[va], pv):.5f}", flush=True)
print("OOF AUC:", {k: round(roc_auc_score(y, v), 5) for k, v in oof.items()})

# ---------------- blend: non-negative least squares on ranks ----------------
r = lambda a: rankdata(a) / len(a)
names = list(runners)
O = np.column_stack([r(oof[k]) for k in names])
T = np.column_stack([r(tep[k]) for k in names])
w, _ = nnls(O, y.astype(float))
w = w / w.sum()
print("blend weights:", dict(zip(names, w.round(3))))
blend_auc = roc_auc_score(y, O @ w)
kb = max(names, key=lambda k: roc_auc_score(y, oof[k]))
print(f"blend OOF AUC {blend_auc:.5f}  (best single {kb}: {roc_auc_score(y, oof[kb]):.5f})")
if blend_auc < roc_auc_score(y, oof[kb]):  # safety: never worse than the best single model
    w = np.array([float(k == kb) for k in names])
    print("blend not better -> using", kb)
pred = np.clip(T @ w, 0, 1)

out = ROOT / "submission-csvs" / ("submission2_quick.csv" if args.quick else "submission2.csv")
out.parent.mkdir(exist_ok=True)
pd.DataFrame({"id": test["id"].values, "attrition": pred}).to_csv(out, index=False)
print("saved", out)


# train (699689, 29) test (299867, 28) rate 0.1779 | catboost=True xgboost=True
# features: 50
# LGBM tuned hold-out AUC 0.83635  {'num_leaves': 3, 'min_child_samples': 321, 'feature_fraction': 0.3660623820296677, 'bagging_fraction': 0.8163113292034231, 'lambda_l1': 0.029136271275829344, 'lambda_l2': 0.0021914033756556643, 'cat_smooth': 77.14259357057202, 'cat_l2': 81.80768694203869, 'min_data_per_group': 948}
# fold 0 lgb        AUC 0.83594
# fold 0 spline_lr  AUC 0.83310
# fold 0 cat        AUC 0.83565
# fold 0 xgb        AUC 0.83581
# fold 1 lgb        AUC 0.83641
# fold 1 spline_lr  AUC 0.83398
# fold 1 cat        AUC 0.83620
# fold 1 xgb        AUC 0.83639
# fold 2 lgb        AUC 0.83517
# fold 2 spline_lr  AUC 0.83244
# fold 2 cat        AUC 0.83486
# fold 2 xgb        AUC 0.83512
# fold 3 lgb        AUC 0.83663
# fold 3 spline_lr  AUC 0.83379
# fold 3 cat        AUC 0.83618
# fold 3 xgb        AUC 0.83651
# fold 4 lgb        AUC 0.83583
# fold 4 spline_lr  AUC 0.83311
# fold 4 cat        AUC 0.83557
# fold 4 xgb        AUC 0.83572
# OOF AUC: {'lgb': 0.83599, 'spline_lr': 0.83328, 'cat': 0.83568, 'xgb': 0.83591}
# blend weights: {'lgb': np.float64(0.381), 'spline_lr': np.float64(0.0), 'cat': np.float64(0.24), 'xgb': np.float64(0.378)}
# blend OOF AUC 0.83614  (best single lgb: 0.83599)

## Kaggle Score - 0.83734