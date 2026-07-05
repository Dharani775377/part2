# Part 2 — Supervised Machine Learning: Build, Train, and Evaluate

Uses `cleaned_data.csv` produced in Part 1 (2,000 rows, online retail order lines).

## Files

- `analysis2.py` — plain-Python script with all preprocessing, training, and evaluation code
- `ml_modeling.ipynb` — the same pipeline as a notebook (outputs cleared; re-run top-to-bottom)
- `cleaned_data.csv` — input dataset (copied from Part 1)
- `plots/07_roc_curve.png` — ROC curve for the logistic regression classifier
- `analysis_output2.txt` — full console output from a reference run
- `requirements.txt` — dependencies

Run with: `pip install -r requirements.txt && python3 analysis2.py`

## 1. Label definitions

- **`y_reg`** = `revenue` (continuous). This is the natural regression target in the dataset — the dollar value of an order line.
- **`y_clf`** = a **"premium order"** flag: `1` if `revenue` is above its **75th percentile** (`revenue > 523.61`), else `0`.

  A literal median split (`y_reg > y_reg.median()`) was considered but rejected: splitting at the median produces an almost exactly 50/50 label by construction, which never triggers — and therefore never exercises — any of the imbalance-handling requirements in this assignment. Flagging the top quartile as "premium" instead (a) creates a genuinely imbalanced target (~75/25), so the imbalance-handling step is meaningful, and (b) is a more realistic business question ("is this a high-value order?") than an arbitrary median cut.

## 2. Feature matrix and encoding decisions

Starting from all 13 columns, the following were dropped or transformed before building `X`:

| Column | Decision | Why |
|---|---|---|
| `revenue` | Removed from `X` | It is `y_reg`, and `y_clf` is derived from it — leaving it in `X` would be direct target leakage. |
| `order_id` | Dropped | A unique identifier with no predictive relationship to the target. |
| `order_date` | Replaced with `order_month`, `order_dow`; original dropped | A raw timestamp string is not usable by a linear/logistic model; month and day-of-week capture any seasonal/weekly pattern instead. |

**Categorical encoding — `customer_segment`, `region`, `product_category`:**
All three are **one-hot encoded** (`pd.get_dummies(..., drop_first=True)`). None of them have a natural order:
- `customer_segment`: Consumer / Corporate / Home Office — no inherent ranking.
- `region`: North / South / East / West / Central — geography, not a scale.
- `product_category`: Electronics / Furniture / Office Supplies / Clothing — no inherent ranking.

Label encoding any of these (e.g., mapping Electronics=0, Furniture=1, Office Supplies=2, Clothing=3) would tell a linear model that Clothing is "3 units away" from Electronics and that Furniture sits exactly halfway between them — a false ordinal relationship that doesn't exist in the data and would distort the learned coefficients. One-hot encoding avoids this by giving each category its own independent binary column; `drop_first=True` removes one column per feature to avoid the dummy-variable trap (perfect multicollinearity with the intercept).

No column in this dataset had a genuine natural order (e.g., Low/Medium/High), so **no label encoding was used**.

**Missing values — `shipping_cost`:** Part 1 deliberately left `shipping_cost` unimputed (29% missing) rather than median-filling it outright. For Part 2:
1. A binary indicator column `shipping_cost_missing` was added **before** the train/test split (this only records *which rows* were missing, not any statistic of the values, so it carries no leakage risk).
2. The actual missing values were filled with the **training-set median only**, computed after the split (see leakage discussion below).

## 3. Leak-free split and scaling

`train_test_split(X, y_reg, y_clf, test_size=0.2, random_state=42)` was used so the regression and classification labels share the exact same 1,600/400 train/test partition.

**Two leakage-sensitive steps were deliberately done *after* the split, using train-only statistics:**
- `shipping_cost` missing values were filled with the median of `X_train["shipping_cost"]` only, then that same number was applied to `X_test`.
- `StandardScaler` was fit only on `X_train` (`scaler.fit(X_train)`), then used to transform both `X_train` and `X_test` (`scaler.transform(...)`).

**Why fitting the scaler on the full dataset would be leakage:** `StandardScaler` learns the mean and standard deviation of each feature. If it were fit on the combined train+test data, the mean/variance it learns would be partly computed from rows the model is never supposed to have seen during training. Every scaled training value would then implicitly encode information about the test set's distribution, so the test-set evaluation would no longer measure how the model generalizes to genuinely unseen data — the reported performance would be optimistically biased. The same logic applies to the median used to fill `shipping_cost`.

## 4. Regression: Linear Regression

| Metric | Value |
|---|---|
| MSE | 888,852.98 |
| R² | 0.2570 |

**Top 3 features by absolute coefficient value** (on standardized features):

| Feature | Coefficient |
|---|---|
| `unit_price` | +478.61 |
| `quantity` | +87.96 |
| `discount_pct` | −77.54 |

**Interpreting the coefficients:** because all features were standardized before fitting, each coefficient is directly comparable and represents the expected change in predicted revenue for a **one-standard-deviation** increase in that feature, holding the others constant.
- A **large positive coefficient** (e.g., `unit_price`: +478.61) means that as that feature increases by one standard deviation, predicted revenue increases by that many dollars — `unit_price` and `quantity` both drive revenue up, which matches the fact that `revenue ≈ quantity × unit_price × (1 − discount)`.
- A **large negative coefficient** (e.g., `discount_pct`: −77.54) means that as that feature increases by one standard deviation, predicted revenue decreases by that many dollars — larger discounts erode revenue, as expected.

## 5. Ridge Regression (alpha=1.0) vs Linear Regression

| Model | MSE | R² |
|---|---|---|
| Linear Regression | 888,852.98 | 0.2570 |
| Ridge (alpha=1.0) | 888,792.55 | 0.2571 |

The two models are nearly identical here. **Why Ridge can produce a different coefficient profile than OLS:** Ridge adds an L2 penalty (`alpha * sum(coef^2)`) to the loss function, which shrinks all coefficients toward zero rather than letting them take whatever value minimizes squared error alone. This matters most when features are correlated or when a model is prone to overfitting — OLS can assign large, unstable coefficients to correlated features (splitting credit for the same signal arbitrarily between them), while Ridge spreads that credit more evenly and produces smaller, more stable coefficients. The `alpha` parameter controls the strength of that shrinkage: `alpha=0` recovers plain OLS, and larger `alpha` shrinks coefficients more aggressively (at the cost of some bias in exchange for lower variance). With `alpha=1.0` and this dataset's relatively low feature correlation, the shrinkage effect is small, which is why Ridge's MSE/R² barely move from OLS's.

## 6. Classification: Logistic Regression

**Imbalance check:** `y_clf_train` is 75.56% class 0 / 24.44% class 1 — the minority class is below the 35% threshold, so imbalance was addressed.

**Chosen method: `class_weight='balanced'`** in `LogisticRegression`, rather than SMOTE. This environment does not have `imbalanced-learn` installed, and `class_weight='balanced'` achieves the same goal (making the minority class matter as much as the majority class during training) without needing an extra library — it reweights each existing training row inversely to its class frequency rather than duplicating or synthesizing new ones.

**Before/after (imbalance handling):**

| Class | Train count (before) | Effective sample weight (after) |
|---|---|---|
| 0 (not premium) | 1,209 | 0.662 |
| 1 (premium) | 391 | 2.046 |

Row counts don't change (no rows are added or removed), but each class-1 row now contributes roughly 3× the weight of a class-0 row during training, which is what balances their influence on the loss function.

**Results (C=1.0, class_weight='balanced'):**

Confusion matrix (rows = actual, cols = predicted):

| | Pred: 0 | Pred: 1 |
|---|---|---|
| **Actual: 0** | 254 | 37 |
| **Actual: 1** | 6 | 103 |

| Metric | Value |
|---|---|
| Accuracy | 0.8925 |
| Precision (class 1) | 0.7357 |
| Recall (class 1) | 0.9450 |
| F1 (class 1) | 0.8273 |
| AUC | 0.9683 |

**Formulas:**
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

**Which metric matters more here, and why:** For a "premium order" flag, a **false negative** (missing an order that is actually premium) means a genuinely high-value customer/order is not flagged for whatever downstream treatment premium orders receive (e.g., priority handling, loyalty outreach, retention follow-up) — a missed revenue opportunity. A **false positive** (flagging an ordinary order as premium) is comparatively cheap — it might mean sending a discount email or perk to someone who wasn't quite top-quartile, a minor cost. Since missing genuine premium orders is more costly than over-flagging borderline ones, **recall is more important than precision** for this task.

**What the AUC means:** AUC = 0.9683 is the probability that, given one randomly chosen premium order and one randomly chosen non-premium order, the model assigns a higher predicted probability to the actual premium order. An AUC this close to 1.0 indicates the model separates the two classes very well — the ROC curve (`plots/07_roc_curve.png`) sits well above the diagonal (random-guess) line across nearly the whole range of thresholds.

## 6b. Decision-threshold sensitivity

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.5967 | 0.9908 | 0.7448 |
| 0.40 | 0.6391 | 0.9908 | 0.7770 |
| 0.50 | 0.7357 | 0.9450 | 0.8273 |
| 0.60 | 0.8226 | 0.9358 | **0.8755** |
| 0.70 | 0.8889 | 0.8073 | 0.8462 |

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

**F1-maximizing threshold: 0.60** (F1 = 0.8755).

**Which metric matters more, and threshold direction:** as argued above, recall is more important than precision for a premium-order flag, since missing a genuinely premium order is costlier than flagging a false one. That means the F1-optimal threshold (0.60) is not necessarily the right business choice — **the threshold should be lowered** below 0.60 (e.g., toward 0.40–0.50) to trade some precision for higher recall, catching more of the true premium orders. **The cost of lowering the threshold** is more false positives: more ordinary orders get incorrectly flagged as premium, which (per the reasoning above) is treated as an acceptable trade-off here, but is not free — every false positive still consumes whatever resource is spent treating an order as premium (e.g., a discount, a priority-support ticket).

## 7. Regularization experiment: C=0.01 vs C=1.0

| Model | Precision | Recall | AUC |
|---|---|---|---|
| C=1.0 (baseline) | 0.7357 | 0.9450 | 0.9683 |
| C=0.01 (strong L2) | 0.6446 | 0.9817 | 0.9495 |

**What `C` controls:** in scikit-learn's `LogisticRegression`, `C` is the **inverse** of the regularization strength — smaller `C` means a **stronger** L2 penalty on the coefficients, shrinking them more aggressively toward zero (mirroring how smaller `C` = larger effective `alpha` in the Ridge sense). **Did reducing C help or hurt here?** It worsened overall performance: AUC dropped from 0.9683 to 0.9495, and precision fell from 0.7357 to 0.6446, even though recall rose slightly (0.9450 → 0.9817). The strong penalty pushes the model toward simpler, flatter decision boundaries, which trades away some of its ability to separate the classes precisely (fewer false negatives, but noticeably more false positives) in exchange for a plainer, lower-variance fit. On this dataset, the baseline `C=1.0` model is not overfitting badly enough to need that much extra shrinkage, so the stronger penalty is a net loss on AUC and precision.

## 8. Bootstrap confidence interval for the AUC difference

500 bootstrap resamples of the test set (`np.random.choice(len(y_clf_test), size=len(y_clf_test), replace=True)`), computing `AUC(C=1.0) - AUC(C=0.01)` on each resample:

| Statistic | Value |
|---|---|
| Mean AUC difference | **+0.0187** |
| 95% CI (2.5th–97.5th percentile) | **[0.0107, 0.0276]** |

**The 95% confidence interval excludes zero** (both bounds are positive). This means the C=1.0 model's AUC advantage over the C=0.01 model is **not** just noise from one particular train/test split — it holds up consistently across resampled versions of the test set, so it's reasonable to conclude C=1.0 genuinely separates the two classes better than the heavily-regularized C=0.01 model on this dataset.

## Summary of key numbers

| Item | Value |
|---|---|
| Linear Regression MSE / R² | 888,852.98 / 0.2570 |
| Ridge Regression MSE / R² | 888,792.55 / 0.2571 |
| Top-3 regression features | `unit_price`, `quantity`, `discount_pct` |
| Logistic Regression (C=1.0) AUC | 0.9683 |
| Logistic Regression (C=0.01) AUC | 0.9495 |
| F1-maximizing threshold | 0.60 |
| Bootstrap mean AUC diff (C=1.0 − C=0.01) | 0.0187, 95% CI [0.0107, 0.0276] (excludes 0) |
