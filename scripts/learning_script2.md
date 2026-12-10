# Learning notes for `script2.py`

Concepts used in [script2.py](script2.py). Topics already covered in [learning_script1.md](learning_script1.md) (gradient boosting basics, log-loss, AUC, K-fold/OOF, early stopping, Optuna/TPE, standardisation) are only summarised here. Read that file first if you want the foundations.

**Contents**
1. What script2 was trying to do, and what happened
2. Why the score plateaus (noise ceiling, additive structure)
3. New feature engineering ideas
4. Frequency encoding
5. XGBoost
6. CatBoost
7. LightGBM, XGBoost and CatBoost compared
8. Splines and GAM-style logistic regression
9. Multi-seed averaging
10. Warm-started Optuna
11. Blending with non-negative least squares on ranks
12. Raw margins vs probabilities (`decision_function`)
13. Engineering practices in the script
14. Reading the results
15. Cheat sheet

---

## 1. What script2 tried, and what happened

| | script1 | script2 |
|---|---|---|
| Models | LightGBM + logistic regression | LightGBM (3 seeds) + XGBoost + CatBoost + spline LR |
| Features | 41 | 50 |
| Blend | Grid search for one weight | Non-negative least squares (NNLS) on ranks |
| OOF AUC | 0.83596 | 0.83614 |
| Kaggle score | 0.83724 | 0.83734 |

The gain was about +0.0001. That is not a failure of coding. It is evidence about the data (section 2).

---

## 2. Why the score plateaus

### 2.1 Irreducible (Bayes) error
For any model, the best achievable AUC is bounded by how much of the label is *random given the features*:
$$ \text{Error}(f)=\underbrace{\text{Bias}^2}_{\text{model too simple}}+\underbrace{\text{Variance}}_{\text{model too sensitive}}+\underbrace{\sigma^2_{\text{noise}}}_{\text{irreducible}} $$
If the label is generated as `y ~ Bernoulli(σ(f*(x)))`, then even the **true** function `f*` leaves randomness in `y`. The AUC of the true probability is the ceiling, the **Bayes-optimal AUC**. No model, however large, can beat it.

### 2.2 Evidence that we are near that ceiling
1. **Depth does not help.** In the experiments, trees with 2, 3, 4, 8 and 31 leaves all landed in the range 0.835 to 0.836. If strong interactions existed, deeper trees would have helped.
2. **Very different model families agree.** LightGBM, XGBoost and CatBoost all reached about 0.8357 to 0.8360 OOF. When unrelated algorithms converge to the same number, the remaining gap to the ceiling is usually small.
3. **A smooth additive model gets close.** The spline logistic regression got 0.833 (the next section explains why it is a bit lower).
4. **Boosting on the spline-LR residuals** (init-score trick) only reached about 0.8358.

### 2.3 Additive structure
The data looks like `logit(P(y=1)) ≈ Σⱼ gⱼ(xⱼ)`, where each `gⱼ` is a smooth function of one feature. This is a **Generalised Additive Model (GAM)**. When the truth is additive, there are few interactions to discover, and extra model capacity only fits noise.

### 2.4 What this means
- "Better model" no longer means "deeper or bigger". Remaining gains are small and come from **variance reduction** (averaging) and **diversity** (blending different algorithms).
- Expect improvements in the 4th decimal place. That is exactly what we saw.
- Be careful with the leaderboard: the public LB is scored on a sample of the test set, so differences of about 0.0001 are within its noise. Trust the 700k-row OOF score more.

---

## 3. New feature engineering ideas

### 3.1 Z-score composite ("risk score")
$$ z_j=\frac{x_j-\bar x_j}{s_j},\qquad \text{risk}=\sum_j \text{sign}_j\; z_j $$
- Uses the **sign** found in EDA (burnout +, engagement −, ...). Standardising first puts every feature on the same scale, so no single feature dominates.
- It is a **fixed-weight linear score**, a crude version of what logistic regression learns. Giving trees this score as one column lets them split on a good combined signal in one step.
- No labels are used (only signs from EDA), so there is no leakage. The mean and standard deviation are computed per frame (train and test separately), which is label-free and harmless here, but see the pitfall below.
- **Pitfall:** computing `mean`/`std` separately on train and test makes a given value map to slightly different z-scores in each. With 700k vs 300k rows from the same distribution the difference is negligible, but the cleaner version fits the statistics on train only.

### 3.2 Non-linear transforms
- `log1p(x) = ln(1+x)`: compresses skewed, positive features (income, years since promotion). A log makes multiplicative effects additive and reduces the influence of long tails.
- Squares (`burnout²`, `engagement²`, `overtime²`): let **linear models** represent curvature. This is polynomial feature expansion: `logit = a·x + b·x²`.
- Trees are invariant to monotone transforms (log, ...) because they only compare orderings, so these features help the linear/spline model, and help trees only through the combination features.

### 3.3 Interaction with an ordinal encoding
`mode_overtime = {Onsite:+1, Hybrid:0, Remote:−1} × overtime`
- Encodes the idea "overtime hurts more for onsite staff". Mapping a category to numbers *by domain knowledge* (and by the EDA rates 24% / 17% / 11%) is called **ordinal encoding**.
- Dummy variables vs ordinal: ordinal is only valid when there is a real order.

### 3.4 Why only a small gain?
EDA showed the structure is additive, so interaction and ratio features add little. They help a little by making the additive structure easier to find.

---

## 4. Frequency encoding

$$ \text{freq}(c)=\frac{\#\{i: c_i=c\}}{N} $$
- Replaces a category by how common it is.
- It is **label-free**, so there is no leakage and no need for out-of-fold computation (target encoding needs both).
- It is computed on train and test together (the counts do not involve `y`).
- Useful when popularity correlates with behaviour. Here job-role effects are weak, so the gain is tiny.

**Comparison with target encoding:** `TE(c) = mean(y | category c)`, often smoothed:
$$ \text{TE}(c)=\frac{n_c\,\bar y_c+m\,\bar y}{n_c+m} $$
It is powerful but must be computed **out-of-fold**, otherwise the row's own label leaks into its own feature. CatBoost does this safely (section 6).

---

## 5. XGBoost

Same family as LightGBM: gradient boosting with second-order (Newton) optimisation. The regularised objective:
$$ \mathcal L=\sum_i \ell(y_i,\hat y_i)+\sum_k\Omega(f_k),\qquad \Omega(f)=\gamma T+\tfrac12\lambda\sum_j w_j^2 $$
where `T` = number of leaves and `w_j` = leaf weights. With `gᵢ` and `hᵢ` the first and second derivatives, the optimal leaf weight and split gain are:
$$ w_j^*=-\frac{G_j}{H_j+\lambda},\qquad \text{Gain}=\tfrac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma $$
(where `G = Σg`, `H = Σh` over the samples in a node).

Parameters used and why:
| Param | Value | Meaning |
|---|---|---|
| `tree_method="hist"` | | Histogram-based split search (fast on big data) |
| `max_depth=3` | | Shallow trees, matching the additive structure |
| `min_child_weight=50` | | Minimum sum of Hessians in a leaf. For logloss `h = p(1−p)`, so this is a smoothness/regularisation control |
| `subsample=0.8`, `colsample_bytree=0.6` | | Row / column subsampling, decorrelating trees |
| `reg_lambda=10` | | L2 on leaf weights |
| `learning_rate=0.03` | | Shrinkage |
| `enable_categorical=True`, `max_cat_to_onehot=1` | | Native categorical splits instead of one-hot |
| `early_stopping_rounds=200` | | Stops when validation AUC stops improving |

- **Depth-wise growth** (XGBoost default) vs LightGBM's **leaf-wise** growth. With depth 3, both are similar.
- `iteration_range=(0, best_iteration+1)` makes `predict` use only trees up to the best iteration (otherwise XGBoost would use all trees, including the overfitting ones after the optimum).
- Why include XGBoost if it is so similar to LightGBM? Slightly different tree-building details give slightly different errors, which is useful diversity (blend weight 0.378 above).

---

## 6. CatBoost

CatBoost ("categorical boosting") has two main ideas.

### 6.1 Ordered target statistics (for categorical features)
Naive target encoding leaks: the row's own label influences its own feature, so the model overfits. CatBoost uses a random permutation of the rows; for row `i`, the encoding uses only rows **before** `i` in the permutation:
$$ \text{TS}_i=\frac{\sum_{j<i,\;c_j=c_i} y_j + a\,p}{\#\{j<i:\,c_j=c_i\}+a} $$
- `p` = prior (global mean), `a` = prior weight (smoothing).
- No row ever sees its own label, so there is no target leakage. This is **ordered target statistics**.
- It also builds **combinations** of categorical features automatically (e.g. `job_role` × `department`).

### 6.2 Ordered boosting
Standard gradient boosting computes residuals with a model that has *seen the same row* → a subtle bias called **prediction shift**. Ordered boosting uses, for each row, a model trained without that row, reducing the bias. This helps on smaller datasets and with categoricals.

### 6.3 Symmetric (oblivious) trees
Every node at the same depth uses the **same** split (feature, threshold). A depth-`d` tree is then a lookup table with `2^d` entries:
- Very fast to evaluate.
- Strong regularisation (the tree is highly constrained).
- Slightly weaker fit per tree, so more trees are needed.

### 6.4 Parameters used
- `depth=5`, `l2_leaf_reg=5`, `learning_rate=0.05`, `iterations=3000` with `od_type="Iter"`, `od_wait=150` (overfitting detector = early stopping), `use_best_model=True`.
- `cat_features=CAT_IDX`: the column positions of categorical features. CatBoost needs these as **strings** (so the script casts `category` → `str` for CatBoost).
- `eval_metric="AUC"`.

---

## 7. LightGBM vs XGBoost vs CatBoost

| | LightGBM | XGBoost | CatBoost |
|---|---|---|---|
| Tree growth | Leaf-wise | Depth-wise | Symmetric (oblivious) |
| Split search | Histogram (+GOSS/EFB) | Histogram / exact | Histogram |
| Categoricals | Gradient-sorted partition | Native partition (`enable_categorical`) | Ordered target statistics |
| Strength | Speed, accuracy on large data | Robust, very widely used | Categoricals, strong defaults, less tuning |
| Overfitting control | `num_leaves`, `min_child_samples` | `max_depth`, `min_child_weight` | Symmetric trees, ordered boosting |

On this data all three tie within about 0.0003 AUC. The ranking between them is within noise, so the practical value is **diversity for the blend**.

---

## 8. Splines and GAM-style logistic regression

### 8.1 The idea
Plain logistic regression assumes `logit = Σ wⱼ xⱼ`, which is a straight line in each feature. EDA showed curved effects (e.g. engagement rate falls 52% → 1.6% across deciles, overtime rises faster at the top). To keep the model linear in its *parameters* but flexible in the features, expand each feature in a **basis**:
$$ g_j(x)=\sum_{k=1}^{K} \beta_{jk}\,B_k(x) $$
and fit the `β` by logistic regression. This is a **GAM**: `logit P(y=1) = β₀ + Σⱼ gⱼ(xⱼ)`.

### 8.2 B-splines
- A B-spline basis function `B_k` is a smooth bump (piecewise polynomial of degree 3, cubic) that is non-zero over only a few neighbouring intervals.
- `SplineTransformer(n_knots=8, degree=3, knots="quantile")`: 8 knots, with knot positions at quantiles of the data (more knots where the data is dense).
- Local support → each coefficient controls only a region; the result is smooth, with continuous first and second derivatives (cubic).
- Fewer knots → smoother but may underfit; more knots → flexible but may overfit. The L2 penalty (`C=0.2`) tames the wiggles.

### 8.3 Choices in the script
- `spl_cols`: numeric features with more than 10 unique values (continuous ones). Features with few levels (e.g. `performance_rating`, `job_level`) are **one-hot encoded** instead (`OneHotEncoder`), because a spline on a handful of integer values is pointless.
- Squares and frequency columns are excluded because they are redundant with the splines.
- `ColumnTransformer` applies different transformations to different column groups in one pipeline step, and (importantly) is **fitted on the training fold only**, then applied to validation and test.
- It is a sparse matrix, so the logistic regression stays fast on 700k rows.

### 8.4 Result and interpretation
OOF AUC 0.8333, a bit **below** the boosters at 0.836, and NNLS gave it weight 0.0. Likely reasons:
- Categorical effects (`job_role`) and small interactions that trees capture.
- Spline smoothness may not match the real shape exactly (e.g. sharp steps).
- Even so, a model with no interactions at all gets within 0.003 of the best, which supports the additive-structure conclusion in section 2.

---

## 9. Multi-seed averaging

Train the same model with different random seeds (`SEED + s`, three seeds) and average the predictions:
- The seed changes row/column subsampling (`bagging_fraction`, `feature_fraction`), so each model's error differs slightly.
- For `n` models with variance `σ²` and pairwise correlation `ρ`:
$$ \text{Var}(\bar f)=\rho\sigma^2+\frac{1-\rho}{n}\sigma^2 $$
- Same-algorithm models are highly correlated (large ρ), so the gain is small. It is the cheapest reliable improvement, but never large.
- Combined with 5-fold averaging on the test predictions, each test row is scored by 15 LightGBM models.
- Early stopping is run per seed, per fold.

---

## 10. Warm-started Optuna

```python
study.enqueue_trial({...best params from script1...})
```
- `enqueue_trial` forces the first trial to be a known good point, then TPE continues from there. The search never ends up worse than what we already had.
- The search space was **narrowed** (e.g. `num_leaves` 3 to 16, `min_child_samples` 100 to 1000), because script1 showed the optimum sits at small trees and strong regularisation. Narrowing the space wastes fewer trials.
- Result: Optuna picked `num_leaves=3`, i.e. each tree is a depth-2 stump-like tree. Another confirmation of the additive structure.
- The final models use `learning_rate=0.02` (vs 0.05 for tuning): a smaller step is slower but usually gives a marginally better optimum, so we tune fast and train slowly.

---

## 11. Blending with non-negative least squares on ranks

### 11.1 Rank transform
`r(p) = rank(p)/N`. Each model's output is mapped to a uniform (0,1] scale. This is needed because the models output different things (probabilities from boosters, a raw log-odds margin from the spline model), and AUC only needs the ordering.

### 11.2 NNLS
Find weights `w` that minimise:
$$ \min_{w\ge 0}\;\|O\,w-y\|_2^2 $$
where `O` is the matrix of rank-transformed OOF predictions (one column per model) and `y` is the 0/1 label. Then normalise `w ← w / Σw` so the weights sum to 1.
- The **non-negativity** constraint means no model gets a negative weight (a model that is "useful when subtracted" is usually just overfitting).
- It tends to give **sparse** weights: here the spline LR was assigned exactly 0, and LightGBM, XGBoost and CatBoost took 0.381 / 0.378 / 0.240.
- Fitting weights on OOF predictions is safe: the OOF rows were never seen by the model that predicted them. With only 4 weights and 700k rows, there is almost no overfitting of the blend.

### 11.3 Why least squares and not AUC directly?
AUC is not differentiable (it is a count of correctly ordered pairs). Least squares on the labels is a smooth, convex surrogate that usually gives very similar weights. A direct alternative would be a pairwise ranking loss, or a grid/Nelder-Mead search maximising OOF AUC.

### 11.4 Safety net
```python
if blend_auc < best_single_auc: use the best single model
```
Guards against a blend that is somehow worse than its best member.

### 11.5 Final test prediction
`pred = T @ w`: the weighted rank-average of the test predictions, where `T` holds the test ranks. The result is a score in [0, 1] and `np.clip` ensures it. It is a valid submission for AUC, but **not a calibrated probability**.

### 11.6 Stacking (the next level)
Instead of fixed weights, train a small model (e.g. logistic regression) on OOF predictions as features, i.e. **stacking**. With models this correlated (0.9+), expect little gain over NNLS.

---

## 12. Raw margins vs probabilities

- `predict_proba` returns `σ(z)`; `decision_function` returns the raw log-odds `z = wᵀx + b`.
- Because `σ` is monotone, both give the **same AUC**. The script uses `decision_function` for the spline LR just because it avoids a needless transform; the rank step then removes any difference in scale.
- **Monotone invariance of AUC:** `AUC(f(s)) = AUC(s)` for any strictly increasing `f`. That is the reason rank averaging cannot hurt individual models' AUC.

---

## 13. Engineering practices in the script

- **Optional imports** (`try: import catboost ... except ImportError: None`): the script still runs, with fewer models, if a package is missing. The runner dictionary is built from what is available.
- **Runner pattern**: each model is a function `(train_idx, val_idx) → (val_pred, test_pred)`. The CV loop is written once, so adding a model is one entry in a dictionary.
- **Same folds for every model**: required for blending, since OOF columns must refer to the same rows and the same held-out status.
- **`argparse`** flags: `--trials`, `--quick` (small subsample for a smoke test).
- **`flush=True`** on prints: shows progress immediately during long runs.
- **Test predictions averaged over folds**: `tep[k] += pt / NF`.
- **Pathlib** for paths (`ROOT / "data"`): works on Windows and Linux.
- **Never touch the raw data**: the script only reads `data/` and writes to `submission-csvs/`.
- **Smoke test first**: a 40k-row `--quick` run catches coding errors in minutes. Be careful that small-sample scores are noisy and not comparable with full-data scores.

---

## 14. Reading the results

```
OOF AUC: lgb 0.83599 | spline_lr 0.83328 | cat 0.83568 | xgb 0.83591
blend weights: lgb 0.381, spline_lr 0.0, cat 0.240, xgb 0.378
blend OOF AUC 0.83614   Kaggle: 0.83734
```
- **Spread across folds** (about 0.8349 to 0.8366) is about ±0.001. Differences smaller than that between models or between submissions are **noise**.
- **Blend gain** of +0.00015 over the best single model is consistent with highly correlated models (high ρ in the variance formula).
- **Public LB vs CV:** LB 0.83734 is above the CV 0.83614. The LB is computed on part of the test set, so it fluctuates around the CV value. It is not evidence of better generalisation.
- **Diminishing returns:** from the baseline 0.8346, feature engineering + tuning gave +0.001, and a 4-model ensemble gave +0.0001 more. This is the typical shape near the noise ceiling.

### What could still help (ranked by expected value)
1. **Check for a distribution shift / duplicates** between train and test (adversarial validation).
2. **Original dataset**: the synthetic data was generated from a real dataset. Adding the original rows as extra training data (when the competition allows it) is the classic way to gain real signal in Playground competitions.
3. **Neural-network** model for diversity (different inductive bias).
4. **Stacking** instead of NNLS.
5. Accept the plateau and stop. If the label noise is the limit, no model can beat it.

---

## 15. Cheat sheet

| Concept | One-liner |
|---|---|
| Bayes error | Randomness in `y` that no model can explain; sets the AUC ceiling |
| GAM | `logit P = β₀ + Σ gⱼ(xⱼ)`: additive, smooth per-feature effects |
| B-spline | Local smooth piecewise-polynomial basis; lets a linear model fit curves |
| Frequency encoding | Replace a category by its relative count; label-free |
| Target encoding | Category → smoothed mean of `y`; must be done out-of-fold |
| Ordered target statistics | CatBoost: encode each row using only earlier rows in a random order |
| Ordered boosting | Avoids prediction shift by never using a model that saw the row |
| Oblivious tree | Same split at every node of one level → a `2^d` lookup table |
| XGBoost leaf weight | `−G/(H+λ)` |
| Multi-seed averaging | Reduces variance; gain limited by correlation ρ |
| NNLS blend | `min ‖Ow − y‖²`, `w ≥ 0`, then normalise; gives sparse weights |
| Rank average | Scale-free blending, valid because AUC depends only on ordering |
| Monotone invariance | `AUC(f(s)) = AUC(s)` for increasing `f` |
| Warm start (Optuna) | Enqueue a known-good trial so the search starts from it |
| Stacking | Train a meta-model on OOF predictions of the base models |
| Adversarial validation | Train a classifier to tell train from test; high AUC = distribution shift |

### Extra formulas
- **Sigmoid:** `σ(z) = 1/(1+e^{−z})`, with `σ'(z) = σ(z)(1−σ(z))` (this is why the Hessian is `p(1−p)`).
- **Log-loss gradient / Hessian w.r.t. the margin:** `g = p − y`, `h = p(1−p)`.
- **Ridge-penalised logistic loss:** `J(w) = −(1/n)Σ[y log p + (1−y) log(1−p)] + (1/2C)‖w‖²`.
- **Ensemble variance:** `ρσ² + (1−ρ)σ²/n`.
- **Standard error of a mean over K folds:** `s/√K`, used to judge whether two CV scores really differ.
