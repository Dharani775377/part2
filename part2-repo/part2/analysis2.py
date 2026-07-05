"""
Part 2 — Supervised Machine Learning: Build, Train, and Evaluate
=================================================================
Loads cleaned_data.csv (output of Part 1), builds a regression model
(Linear/Ridge Regression predicting `revenue`) and a classification model
(Logistic Regression predicting a "premium order" flag), evaluates both
rigorously, and saves all plots to plots/.

Run:  python3 analysis2.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import (
    mean_squared_error, r2_score,
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score,
    precision_score, recall_score, f1_score,
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# 1. LOAD + DEFINE LABELS
# ---------------------------------------------------------------------------
section("1. Load data and define labels")

df = pd.read_csv("cleaned_data.csv")
print(f"Loaded cleaned_data.csv -> shape {df.shape}")

# Continuous regression target
y_reg_full = df["revenue"].copy()

# Binary classification target: "premium order" = revenue in the top quartile.
# (A median split would be ~50/50 by construction and would not exercise any
# imbalance-handling technique, so we use the 75th percentile instead — see
# README for the justification.)
revenue_p75 = y_reg_full.quantile(0.75)
y_clf_full = (y_reg_full > revenue_p75).astype(int)
print(f"Revenue 75th percentile threshold: {revenue_p75:.2f}")
print(f"y_clf class balance (full data):\n{y_clf_full.value_counts()}")
print(f"y_clf class balance (%):\n{(y_clf_full.value_counts(normalize=True) * 100).round(2)}")

# ---------------------------------------------------------------------------
# 2. FEATURE ENGINEERING + ENCODING
# ---------------------------------------------------------------------------
section("2. Feature matrix construction and encoding")

X = df.drop(columns=["revenue"]).copy()

# order_id is a unique identifier -> no predictive signal, drop it.
X = X.drop(columns=["order_id"])

# order_date -> extract simple calendar features, then drop the raw timestamp
# (a raw date string carries no usable signal for a linear/logistic model).
X["order_date"] = pd.to_datetime(X["order_date"])
X["order_month"] = X["order_date"].dt.month
X["order_dow"] = X["order_date"].dt.dayofweek
X = X.drop(columns=["order_date"])

# Categorical columns: customer_segment, region, product_category.
# None of these have a natural order (Consumer/Corporate/Home Office,
# North/South/East/West/Central, Electronics/Furniture/Office Supplies/
# Clothing are all unordered nominal categories) -> one-hot encode all three,
# dropping the first level of each to avoid multicollinearity (the dummy-
# variable trap). Label-encoding them would impose a false 0 < 1 < 2 < ...
# ordinal relationship between categories that have no such relationship,
# which would mislead a linear model into treating "distance" between
# category codes as meaningful.
cat_cols = ["customer_segment", "region", "product_category"]
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# shipping_cost has missing values (see Part 1 README: 29% missing, so it was
# deliberately left unimputed). Add a missingness indicator flag now (this is
# safe pre-split because it only encodes *which rows* are missing, not any
# statistic of the values) and defer the actual numeric imputation until
# after the train/test split so the fill value is learned from the training
# data only (see step 3).
X["shipping_cost_missing"] = X["shipping_cost"].isna().astype(int)

feature_names_before_split = X.columns.tolist()
print(f"Feature matrix shape: {X.shape}")
print(f"Features: {feature_names_before_split}")

# ---------------------------------------------------------------------------
# 3. LEAK-FREE TRAIN/TEST SPLIT, IMPUTATION, AND SCALING
# ---------------------------------------------------------------------------
section("3. Train/test split, imputation, and scaling (leak-free)")

X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
    X, y_reg_full, y_clf_full, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# Impute shipping_cost with the TRAINING median only, then apply that same
# number to the test set. Computing the median from the full dataset (train
# + test) would leak information about the test set's distribution into
# training-time preprocessing -- exactly the same leakage risk called out
# below for the scaler.
shipping_median_train = X_train["shipping_cost"].median()
X_train["shipping_cost"] = X_train["shipping_cost"].fillna(shipping_median_train)
X_test["shipping_cost"] = X_test["shipping_cost"].fillna(shipping_median_train)
print(f"shipping_cost median learned from TRAIN only: {shipping_median_train:.2f}")

# Fit StandardScaler on the TRAINING features only, then transform both sets
# with that fitted scaler. Fitting on the full dataset (or on X_test at all)
# would let the mean/variance of the test set influence the scaling applied
# to the training data -- i.e., the model would be indirectly trained using
# statistics it should never have seen, which is data leakage and produces
# an overly optimistic evaluation.
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

feature_names = X_train.columns.tolist()

# ---------------------------------------------------------------------------
# 4. REGRESSION: LINEAR REGRESSION
# ---------------------------------------------------------------------------
section("4. Linear Regression (predicting revenue)")

lin_reg = LinearRegression()
lin_reg.fit(X_train_scaled, y_reg_train)
y_pred_reg = lin_reg.predict(X_test_scaled)

mse_lin = mean_squared_error(y_reg_test, y_pred_reg)
r2_lin = r2_score(y_reg_test, y_pred_reg)
print(f"Linear Regression -> MSE: {mse_lin:.4f}   R2: {r2_lin:.4f}")

coef_df = pd.DataFrame({"feature": feature_names, "coefficient": lin_reg.coef_}).sort_values(
    "coefficient", key=np.abs, ascending=False
)
print("\nCoefficients (sorted by |value|):")
print(coef_df.to_string(index=False))
top3 = coef_df.head(3)
print(f"\nTop 3 features by |coefficient|:\n{top3.to_string(index=False)}")

# ---------------------------------------------------------------------------
# 5. REGRESSION: RIDGE REGRESSION
# ---------------------------------------------------------------------------
section("5. Ridge Regression (alpha=1.0)")

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_reg_train)
y_pred_ridge = ridge.predict(X_test_scaled)

mse_ridge = mean_squared_error(y_reg_test, y_pred_ridge)
r2_ridge = r2_score(y_reg_test, y_pred_ridge)
print(f"Ridge Regression   -> MSE: {mse_ridge:.4f}   R2: {r2_ridge:.4f}")

print("\nLinear vs Ridge comparison:")
comp_df = pd.DataFrame(
    {"Model": ["Linear Regression", "Ridge (alpha=1.0)"], "MSE": [mse_lin, mse_ridge], "R2": [r2_lin, r2_ridge]}
)
print(comp_df.to_string(index=False))

# ---------------------------------------------------------------------------
# 6. CLASSIFICATION: LOGISTIC REGRESSION (baseline, C=1.0)
# ---------------------------------------------------------------------------
section("6. Logistic Regression classification (premium order flag)")

train_counts = y_clf_train.value_counts()
train_pct = y_clf_train.value_counts(normalize=True) * 100
print(f"y_clf_train class counts:\n{train_counts}")
print(f"y_clf_train class % :\n{train_pct.round(2)}")

minority_pct = train_pct.min()
print(f"\nMinority class share: {minority_pct:.2f}%")
if minority_pct < 35:
    print("Minority class < 35% -> imbalance correction applied: class_weight='balanced'")
    print("(SMOTE would be an equally valid choice; class_weight='balanced' is used here")
    print(" because it requires no extra oversampling library and reweights the existing")
    print(" training rows internally rather than duplicating/synthesizing new ones.)")
    clf_class_weight = "balanced"
else:
    print("Minority class >= 35% -> no imbalance correction needed")
    clf_class_weight = None

# "Before" -> naive class weighting (every row weight = 1), "after" -> the
# effective weights class_weight='balanced' assigns internally. This is the
# before/after comparison for the imbalance-handling step.
from sklearn.utils.class_weight import compute_class_weight

classes = np.array([0, 1])
balanced_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_clf_train)
before_after = pd.DataFrame(
    {
        "class": classes,
        "train_count (before)": [int((y_clf_train == c).sum()) for c in classes],
        "sample_weight (after, class_weight='balanced')": balanced_weights,
    }
)
print("\nBefore/after imbalance handling:")
print(before_after.to_string(index=False))

log_reg = LogisticRegression(max_iter=1000, C=1.0, class_weight=clf_class_weight, random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_clf_train)

y_pred_clf = log_reg.predict(X_test_scaled)
y_proba_clf = log_reg.predict_proba(X_test_scaled)[:, 1]

cm = confusion_matrix(y_clf_test, y_pred_clf)
print(f"\nConfusion matrix (rows=actual, cols=predicted):\n{cm}")
print(f"\nClassification report:\n{classification_report(y_clf_test, y_pred_clf, digits=4)}")

fpr, tpr, _ = roc_curve(y_clf_test, y_proba_clf)
auc_baseline = roc_auc_score(y_clf_test, y_proba_clf)
print(f"AUC (C=1.0, class_weight='{clf_class_weight}'): {auc_baseline:.4f}")

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC = {auc_baseline:.3f})", color="C0")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Premium Order Classifier")
plt.annotate(f"AUC = {auc_baseline:.3f}", xy=(0.6, 0.2), fontsize=11,
             bbox=dict(boxstyle="round", facecolor="white", edgecolor="C0"))
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("plots/07_roc_curve.png", dpi=150)
plt.close()
print("Saved plots/07_roc_curve.png")

# ---------------------------------------------------------------------------
# 6b. DECISION-THRESHOLD SENSITIVITY
# ---------------------------------------------------------------------------
section("6b. Decision-threshold sensitivity (0.30 -> 0.70)")

thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]
rows = []
for t in thresholds:
    preds_t = (y_proba_clf >= t).astype(int)
    p = precision_score(y_clf_test, preds_t, zero_division=0)
    r = recall_score(y_clf_test, preds_t, zero_division=0)
    f1 = f1_score(y_clf_test, preds_t, zero_division=0)
    rows.append({"Threshold": t, "Precision": p, "Recall": r, "F1": f1})

threshold_df = pd.DataFrame(rows)
print(threshold_df.to_string(index=False))
best_row = threshold_df.loc[threshold_df["F1"].idxmax()]
print(f"\nF1-maximizing threshold: {best_row['Threshold']} (F1={best_row['F1']:.4f})")

# ---------------------------------------------------------------------------
# 7. REGULARIZATION EXPERIMENT (C=0.01 vs C=1.0)
# ---------------------------------------------------------------------------
section("7. Regularization experiment: C=0.01 vs C=1.0")

log_reg_strong = LogisticRegression(max_iter=1000, C=0.01, class_weight=clf_class_weight, random_state=RANDOM_STATE)
log_reg_strong.fit(X_train_scaled, y_clf_train)
y_pred_strong = log_reg_strong.predict(X_test_scaled)
y_proba_strong = log_reg_strong.predict_proba(X_test_scaled)[:, 1]

precision_base = precision_score(y_clf_test, y_pred_clf, zero_division=0)
recall_base = recall_score(y_clf_test, y_pred_clf, zero_division=0)
precision_strong = precision_score(y_clf_test, y_pred_strong, zero_division=0)
recall_strong = recall_score(y_clf_test, y_pred_strong, zero_division=0)
auc_strong = roc_auc_score(y_clf_test, y_proba_strong)

reg_comp_df = pd.DataFrame(
    {
        "Model": ["C=1.0 (baseline)", "C=0.01 (strong L2)"],
        "Precision": [precision_base, precision_strong],
        "Recall": [recall_base, recall_strong],
        "AUC": [auc_baseline, auc_strong],
    }
)
print(reg_comp_df.to_string(index=False))

# ---------------------------------------------------------------------------
# 8. BOOTSTRAP CONFIDENCE INTERVAL FOR AUC DIFFERENCE
# ---------------------------------------------------------------------------
section("8. Bootstrap 95% CI for AUC difference (C=1.0 minus C=0.01)")

n_boot = 500
y_clf_test_arr = y_clf_test.to_numpy()
diffs = np.empty(n_boot)

rng_state = np.random.RandomState(RANDOM_STATE)
for i in range(n_boot):
    idx = rng_state.choice(len(y_clf_test_arr), size=len(y_clf_test_arr), replace=True)
    y_sample = y_clf_test_arr[idx]
    # A bootstrap sample can occasionally contain only one class; AUC is
    # undefined in that case, so such (rare) draws are skipped.
    if len(np.unique(y_sample)) < 2:
        diffs[i] = np.nan
        continue
    proba1_sample = y_proba_clf[idx]
    proba2_sample = y_proba_strong[idx]
    auc1 = roc_auc_score(y_sample, proba1_sample)
    auc2 = roc_auc_score(y_sample, proba2_sample)
    diffs[i] = auc1 - auc2

diffs_valid = diffs[~np.isnan(diffs)]
mean_diff = diffs_valid.mean()
ci_low, ci_high = np.percentile(diffs_valid, [2.5, 97.5])
print(f"Valid bootstrap samples: {len(diffs_valid)} / {n_boot}")
print(f"Mean AUC difference (C=1.0 - C=0.01): {mean_diff:.4f}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
excludes_zero = (ci_low > 0) or (ci_high < 0)
print(f"CI excludes zero: {excludes_zero}")

# ---------------------------------------------------------------------------
# SUMMARY (values a README can reference)
# ---------------------------------------------------------------------------
section("SUMMARY OF KEY NUMBERS")
print(f"Linear Regression:  MSE={mse_lin:.4f}  R2={r2_lin:.4f}")
print(f"Ridge Regression:   MSE={mse_ridge:.4f}  R2={r2_ridge:.4f}")
print(f"Top-3 |coef| features: {top3['feature'].tolist()}")
print(f"Logistic (C=1.0) AUC: {auc_baseline:.4f}")
print(f"Logistic (C=0.01) AUC: {auc_strong:.4f}")
print(f"F1-maximizing threshold: {best_row['Threshold']}")
print(f"Bootstrap mean AUC diff: {mean_diff:.4f}  95% CI: [{ci_low:.4f}, {ci_high:.4f}]  excludes_zero={excludes_zero}")
