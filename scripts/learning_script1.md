# Learning notes for `script1.py`

Every concept used in [script1.py](script1.py), in the order it appears in the script. Each section covers what it is, the maths, why we used it here, and the pitfalls.

**Contents**
1. Problem framing
2. EDA
3. Feature engineering
4. Gradient boosting and LightGBM
5. Categorical features in LightGBM
6. Regularisation and hyperparameters
7. Hyperparameter tuning with Optuna (TPE)
8. Validation: hold-out, K-fold, OOF
9. Early stopping
10. Logistic regression
11. Feature scaling and one-hot encoding
12. Evaluation metric: ROC AUC
13. Ensembling and rank averaging
14. Reproducibility and data hygiene
15. Quick-revision cheat sheet

---

## 1. Problem framing

- **Task:** binary classification. The target is `attrition` (Yes = 1, No = 0).
- **Class balance:** about 17.8% positives, which is mildly imbalanced.
- **Output:** we need a **probability** `P(y=1 | x)` in [0, 1], not a class label, because the metric is AUC.
- **Supervised learning:** learn `f(x) ≈ P(y=1|x)` from labelled pairs `(xᵢ, yᵢ)`.
- **Train / test:** the model is fitted on `train.csv` (labels known). `test.csv` has no labels and is used only for the final prediction.

**Generalisation** is the goal. We want low error on unseen data, not just on the training rows.
- Overfitting: low train error, high test error (the model memorised noise).
- Underfitting: high error on both (the model is too simple).
- Bias-variance trade-off: `Expected error = Bias² + Variance + Irreducible noise`.
  - Simple model: high bias, low variance.
  - Complex model: low bias, high variance.

---

## 2. EDA (Exploratory Data Analysis)

What the script does:
- `shape` and `isna().sum()` to check size and missing values (none here).
- `y.mean()` for the base rate (0.178).
- Correlation of each numeric feature with the target.
- Group means, e.g. attrition rate by `work_mode`.

### Pearson correlation
$$ r_{xy}=\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i (x_i-\bar x)^2}\sqrt{\sum_i (y_i-\bar y)^2}} \in[-1,1] $$
- `r > 0`: the feature rises with the target. `r < 0`: it falls. `r ≈ 0`: no *linear* relationship.
- With a binary `y` this is the **point-biserial correlation**.
- It only captures **linear** relationships. A feature with r ≈ 0 can still matter through non-linear effects or interactions, which is why we use tree models as well.
- Correlation is not causation.

### Group-by mean (target rate per category)
`P(y=1 | category = c)` is a quick test for whether a category matters. For example, Onsite 24% vs Remote 11% is a strong signal. Gender and department were nearly flat, so they carry little signal.

### Findings used downstream
- Burnout (+), engagement (−), manager support (−), work-life balance (−), overtime (+) and work mode are the strongest signals.
- Strong signals are worth combining in feature engineering.

---

## 3. Feature engineering (`fe()`)

Feature engineering creates new columns that make the signal easier for the model to use.

| Type | Example in script | Rationale |
|---|---|---|
| **Difference** | `burnout − engagement`, `burnout − support`, `last_review − performance` | Captures the gap between two related signals. Trees find differences hard to build because they split on one feature at a time. |
| **Aggregate / composite** | `wellbeing_mean = (eng + support + WLB − burnout)/4` | Averages several noisy signals into one stronger one. |
| **Interaction (product)** | `overtime × burnout`, `engagement × support`, `salary_hike × performance` | Lets the effect of one feature depend on another. |
| **Ratio** | `income / job_level`, `income / (total_years+1)`, `years_at_company / (total_years+1)`, `years_since_promo / (years_at_company+1)`, `prior_cos / (total_years+1)` | Normalises by scale, e.g. relative pay or relative tenure. |
| **Combination** | `overtime + commute/30` | Adds up the total burden. |
| **Categorical cross** | `role_dept = job_role + "\|" + department` | Captures category-pair effects. |
| **Type cast** | `uses_ai_tools_at_work` bool → int | Models need numbers. |

Details:
- The `+1` in denominators avoids **division by zero**.
- `clip(lower=1)` guards against a zero job level.
- Features are built for **train and test together** with the same function, so the columns are identical.
- **No target leakage:** none of these features use `y`. Leakage means using information that would not exist at prediction time, which inflates validation scores.
- **Linear models** benefit most from engineered interactions and ratios, because they cannot build them on their own. **Tree models** can approximate them but need many splits to do so.
- **Curse of dimensionality:** more features means more noise and more overfitting risk. With 700k rows this is fine.

---

## 4. Gradient boosting and LightGBM

### 4.1 Decision tree
- A tree recursively splits the data on `feature ≤ threshold` to make groups that are as **pure** as possible.
- Leaves hold a prediction (a value).
- Gini impurity: `G = 1 − Σₖ pₖ²`. Entropy: `H = −Σₖ pₖ log pₖ`.
- Gradient boosting trees (below) are *regression* trees fitted to gradients, so they use a squared-error-style gain instead.
- Trees are scale-invariant (no scaling needed), handle non-linearity and interactions automatically, and are robust to outliers. A single tree overfits easily.

### 4.2 Ensembles
- **Bagging** (e.g. random forest): train many trees on bootstrap samples in parallel and average them. It reduces variance.
- **Boosting**: train trees **sequentially**, each one correcting the previous errors. It reduces bias. This is what LightGBM does.

### 4.3 Gradient boosting: the maths
Build an additive model:
$$ F_M(x)=F_0+\eta\sum_{m=1}^{M} h_m(x) $$
- `F₀`: initial prediction (log-odds of the base rate).
- `hₘ`: the m-th tree.
- `η`: **learning rate** (shrinkage).

At each step, minimise a loss `L` by gradient descent in function space:
1. Compute **pseudo-residuals**: `gᵢ = −∂L(yᵢ, F(xᵢ)) / ∂F(xᵢ)`.
2. Fit a tree `hₘ` to those residuals.
3. Update `F ← F + η·hₘ`.

**Binary log-loss** (cross-entropy), with `p = σ(F) = 1/(1+e^{−F})`:
$$ L=-\big[y\log p+(1-y)\log(1-p)\big] $$
Its negative gradient is simply `y − p`, the residual in probability space. The model works in **log-odds** (logit) space, and the sigmoid maps it to a probability.

**LightGBM** uses a second-order (Newton) approximation with gradient `g` and Hessian `h = p(1−p)`. The leaf weight and split gain are:
$$ w^*=-\frac{\sum g}{\sum h+\lambda},\qquad \text{Gain}=\tfrac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\Big]-\gamma $$
- `λ` is the L2 regularisation on leaf weights. `γ` is the minimum gain to split.

### 4.4 What makes LightGBM fast
- **Histogram binning:** continuous features are bucketed into at most 255 bins, so split search is O(bins) rather than O(rows).
- **Leaf-wise (best-first) growth:** it always splits the leaf with the largest gain. This reaches lower loss than level-wise growth for the same number of leaves, but can overfit, so `num_leaves` and `min_child_samples` matter.
- **GOSS and EFB:** techniques for sampling and for bundling sparse features.
- **Native categorical support** (see section 5).

### 4.5 Why it works well here
Tabular data with non-linear relationships and interactions is where boosting usually wins.

---

## 5. Categorical features in LightGBM

- Columns are cast to pandas `category` dtype, which LightGBM then treats natively (no one-hot encoding).
- LightGBM sorts the categories by the gradient statistic `Σg / (Σh + cat_smooth)` and finds the best split *over that ordering*. This is the Fisher-style optimal partition, much better than the ordinal order.
- **`cat_smooth`**: smooths the statistic for rare categories (shrinks it toward the mean).
- **`cat_l2`**: extra L2 regularisation on categorical splits.
- **`min_data_per_group`**: minimum samples per category group in a split.
- Why the tuning of these? High-cardinality categories (`job_role` has 25 values, `role_dept` has 200) can overfit easily.
- Train and test must share the same category set. We concatenate them before casting `category` so the codes match.

---

## 6. Regularisation and hyperparameters (what each knob does)

| Param | Meaning | Effect |
|---|---|---|
| `learning_rate` (η) | Step size per tree | Lower = more trees needed but better generalisation |
| `num_leaves` | Max leaves per tree | Controls complexity (the main one) |
| `min_child_samples` | Min rows in a leaf | Higher = smoother, less overfitting |
| `feature_fraction` | Fraction of features per tree | Decorrelates trees (like random forest) |
| `bagging_fraction` + `bagging_freq` | Row subsampling | Reduces variance; speeds up training |
| `lambda_l1` | `α·Σ\|w\|` | Pushes leaf weights to 0 (sparsity) |
| `lambda_l2` | `λ·Σw²` | Shrinks leaf weights |
| `n_estimators` / rounds | Number of trees | Found by early stopping |

- **L1 (Lasso)** vs **L2 (Ridge)** penalties: `Loss + α‖w‖₁` vs `Loss + λ‖w‖₂²`.
- A **hyperparameter** is set before training (e.g. `num_leaves`). A **parameter** is learned during training (e.g. the leaf values).
- `lr × trees` trade-off: halving the learning rate roughly doubles the trees needed.

---

## 7. Hyperparameter tuning with Optuna

- **Grid search:** try every combination (exponential cost).
- **Random search:** sample at random (often better than grid, because only a few params matter).
- **Bayesian optimisation / TPE (what Optuna uses):** models which parameter regions looked good.
  - It splits past trials into "good" (the top γ fraction) and "bad".
  - It fits densities `l(x)` for good and `g(x)` for bad.
  - It picks the next `x` that maximises `l(x)/g(x)`, which is roughly the expected improvement.
- `suggest_int(..., log=True)` / `suggest_float(..., log=True)` sample on a **log scale**, which is right for parameters spanning orders of magnitude (`lambda_l2` from 0.001 to 100, `num_leaves`).
- Our process: in the **tuning stage** we use a fixed `learning_rate=0.05` for speed. In the **final stage** we use the best params at `learning_rate=0.03`, which is slower but a bit better.
- Seeds (`TPESampler(seed=42)`) make the search reproducible.
- Caveat: tuning on one hold-out split overfits that split a little. The CV stage then gives an honest estimate.

---

## 8. Validation strategy

### 8.1 Why validate
Training AUC is optimistic. We need data the model has not trained on.

### 8.2 Hold-out
`train_test_split(test_size=0.2, stratify=y)`: 80% to fit, 20% to evaluate.
- **Stratified** keeps the class ratio (17.8%) the same in each part. This matters for imbalanced data.

### 8.3 K-fold cross-validation (K = 5)
- Split the data into 5 folds. Train on 4 and validate on 1, rotating. Every row is validated once.
- `StratifiedKFold(5, shuffle=True, random_state=42)`.
- **CV score** = mean across folds (or the score on the pooled OOF predictions).
- It gives a more reliable estimate than a single split and uses all the data.
- The **fold-to-fold spread** (here 0.829 to 0.841 on the small test) shows the noise in the estimate.

### 8.4 OOF (out-of-fold) predictions
- `oof[va] = model.predict(X[va])`: each row is predicted by a model that never saw it.
- Used for (a) an honest overall score and (b) choosing **blend weights** without peeking at the test set.

### 8.5 Test prediction averaging
Each fold's model predicts the test set and the predictions are averaged: `te += pred / 5`. This is a free ensemble of 5 models and it reduces variance.

---

## 9. Early stopping

- Monitor the validation metric each boosting round. Stop when it has not improved for `N` rounds (patience, here 100 or 150) and keep the best iteration.
- It finds the number of trees automatically and **prevents overfitting** (more trees keep fitting noise after a point).
- Caveat: the validation fold is used to choose the stopping point, so the score is very slightly optimistic. A nested scheme is stricter, but the effect is tiny here.

---

## 10. Logistic regression

A linear model for probabilities:
$$ P(y=1|x)=\sigma(w^\top x+b),\qquad \sigma(z)=\frac1{1+e^{-z}} $$
- Equivalent to: **log-odds are linear in the features**, `log(p/(1−p)) = wᵀx + b`.
- Each coefficient `wⱼ` is the change in log-odds per unit of `xⱼ`, so `e^{wⱼ}` is an **odds ratio**.
- **Fit by maximum likelihood**, i.e. minimise the log-loss (cross-entropy) over the data:
$$ J(w)=-\frac1n\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big]+\frac1{2C}\|w\|_2^2 $$
  - `C` (in scikit-learn) is the **inverse regularisation strength**: smaller C means stronger L2.
  - The gradient is `∇J = (1/n) Xᵀ(p − y) + w/C`. The loss is convex, so there is one global optimum.
  - It is solved iteratively (lbfgs here), hence `max_iter`.
- **Why included:** the target looks close to a linear function of the scores (burnout, engagement, ...), so a linear model scores almost as well as boosting (0.833 vs 0.834). It makes different errors from the trees, so it blends well.
- Strengths: fast, stable, interpretable, calibrated. Weakness: it cannot find non-linear effects or interactions unless you engineer them (hence our engineered features).

---

## 11. Feature scaling and one-hot encoding

### Standardisation (`StandardScaler`)
$$ z=\frac{x-\mu}{\sigma} $$
- `μ` and `σ` are computed **on the training fold only**, then applied to the validation and test rows. Fitting the scaler on all data would leak validation information.
- Needed for logistic regression because regularisation penalises coefficients, and the coefficient size depends on the feature scale. It also makes the solver converge faster.
- **Not needed for trees** (they only compare orderings), which is why LightGBM gets the raw features.

### One-hot encoding (`pd.get_dummies`)
- A category with `k` levels becomes `k` binary columns. This is needed because linear models cannot use string categories, and integer codes would impose a fake order.
- With an unregularised intercept and all `k` columns, the dummies are collinear (the dummy trap). L2 regularisation makes the problem well-posed anyway.
- We drop `role_dept` for the linear model because it would add about 200 sparse columns.

---

## 12. Evaluation metric: ROC AUC

- **Confusion matrix** at threshold `t`: TP, FP, TN, FN.
- **TPR (recall)** `= TP/(TP+FN)`. **FPR** `= FP/(FP+TN)`.
- **ROC curve:** plot TPR vs FPR as `t` sweeps from 1 to 0.
- **AUC** = area under that curve.

**Probabilistic interpretation:**
$$ \text{AUC}=P\big(\hat p(x^+)>\hat p(x^-)\big) $$
The chance that a randomly chosen positive is scored higher than a randomly chosen negative (ties count 0.5). It is also the normalised **Mann-Whitney U** statistic.

Key properties:
- 0.5 = random; 1.0 = perfect ranking.
- It depends **only on the ranking** of the predictions, so any strictly increasing transform of the scores (including rank-averaging) leaves it unchanged.
- **Threshold-independent**, and fairly robust to class imbalance (unlike accuracy: predicting "No" for everyone gets 82% accuracy but AUC 0.5).
- It does **not** measure calibration. A model can have a great AUC with badly calibrated probabilities. Competitions that score on AUC do not care.
- For imbalanced data with a focus on the rare class, PR-AUC may be more informative, but our metric is ROC AUC.
- LightGBM tracks it as `metric="auc"` for early stopping.

---

## 13. Ensembling and rank averaging

- **Why ensembles work:** if models have errors that are not perfectly correlated, averaging reduces variance. For `n` models with variance σ² and pairwise correlation ρ:
$$ \text{Var}(\bar f)=\rho\sigma^2+\frac{1-\rho}{n}\sigma^2 $$
  The lower the correlation ρ, the larger the gain. A tree model and a linear model have lower ρ than two tree models.
- **Rank averaging:** convert each model's predictions to ranks scaled into (0, 1], `r(p) = rank(p)/n`, then take the weighted average:
$$ \hat p = w\, r(\hat p_{\text{gbm}}) + (1-w)\, r(\hat p_{\text{lr}}) $$
  - It is robust to the models having different probability scales.
  - Because AUC only uses the ordering, this is a natural fit. The result is a score in [0, 1], valid for the submission, but not a calibrated probability.
- **Weight selection:** a grid over `w ∈ {0, 0.05, ..., 1}`, picking the best OOF AUC. Choosing one scalar on 700k OOF rows barely overfits.
- Note: the test-set rank is computed within the test set, which is fine for AUC.
- Same-model averaging: averaging the 5 fold models is also a form of bagging.

---

## 14. Reproducibility and data hygiene

- **Fixed seeds** (`SEED=42`, `seed + fold`) so results repeat.
- **Read-only data:** the script only reads `data/` and writes to `submission-csvs/`.
- **Leakage checklist** (done in this script):
  - Scalers and encoders are fitted on the training fold only (the scaler) or are label-free (dummies, category codes).
  - Engineered features do not use the target.
  - Blend weights come from OOF predictions, not from the test set.
- **Train/test consistency:** same columns, same dtypes, same category levels.
- **Submission format:** `id,attrition` with a probability for every test `id`.
- **Environment:** pinned versions in `requirements.txt` for repeatability.
- `--quick` flag: subsample for a fast smoke test. Never submit that output.

---

## 15. Cheat sheet

| Concept | One-liner |
|---|---|
| Sigmoid | `σ(z) = 1/(1+e^{-z})`, maps log-odds to a probability |
| Log-loss | `−[y log p + (1−y) log(1−p)]` |
| Gradient of log-loss w.r.t. logit | `p − y` |
| Boosting | Sequentially add trees that fit the residual gradient; `F ← F + η·h` |
| Leaf weight | `−G/(H+λ)` |
| Bagging vs boosting | Bagging cuts variance (parallel); boosting cuts bias (sequential) |
| L1 / L2 | Sparsity / shrinkage |
| Stratified K-fold | Keeps the class ratio in each fold |
| OOF | Every row predicted by a model that did not train on it |
| Early stopping | Stop when validation stops improving |
| TPE | Bayesian search comparing the good vs bad trial densities |
| StandardScaler | `(x−μ)/σ`, fitted on train only |
| AUC | P(positive scored above negative); rank-only metric |
| Rank average | Blend ranks, valid for AUC, scale-free |
| Leakage | Information from validation/test/target leaking into training |

### Results from the smoke test (60k rows) for reference
- Baseline LightGBM on raw features: about 0.8346 AUC (full data, hold-out).
- Smoke test with engineered features: LightGBM OOF about 0.834, logistic regression 0.833, blend about 0.8345.
- The high linear score suggests the signal is close to additive, so large gains from more tuning are unlikely.
- These are smoke-test figures. The full-data run will give the real scores.

### Ideas to explore next (extra revision topics)
- Target encoding, frequency encoding.
- CatBoost / XGBoost and a wider ensemble.
- Stacking (a meta-model trained on OOF predictions).
- Probability calibration (Platt scaling, isotonic regression).
- SHAP values for model interpretation.
- Adversarial validation (checking train/test distribution shift).
