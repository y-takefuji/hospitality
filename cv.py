import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import FeatureAgglomeration
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from scipy.stats import spearmanr

# ============================================================
# 1. Load Data
# ============================================================
df = pd.read_csv('Tourism_Hospitality_Industry_Analysis.csv')

target_col = 'Tourist_Satisfaction_Score'
y = df[target_col]
X_raw = df.drop(columns=[target_col])

# ============================================================
# 2. Encode string columns
# ============================================================
all_cols       = list(X_raw.columns)
string_indices = [0, 1, 5, 10]
string_cols    = [all_cols[i] for i in string_indices]

X_encoded = X_raw.copy()
for col in string_cols:
    X_encoded[col] = X_encoded[col].astype('category').cat.codes

X = X_encoded.copy()

print(f"String columns (label-encoded): {string_cols}")
print(f"Target: {target_col}")

# ============================================================
# 3. Dataset Shape & Target Distribution
# ============================================================
print("\n" + "="*60)
print("DATASET SHAPE & TARGET DISTRIBUTION")
print("="*60)

print(f"\nFull DataFrame shape : {df.shape}")
print(f"Feature matrix shape : {X.shape}  →  {X.shape[0]} samples, {X.shape[1]} features")
print(f"Target vector shape  : {y.shape}")

target_mean = y.mean()

print(f"\nTarget Column: '{target_col}'")
print(f"{'─'*40}")
print(f"  Count    : {y.count()}")
print(f"  Mean     : {target_mean:.4f}  ← binarization threshold")
print(f"  Std      : {y.std():.4f}")
print(f"  Min      : {y.min():.4f}")
print(f"  25%      : {y.quantile(0.25):.4f}")
print(f"  Median   : {y.median():.4f}")
print(f"  75%      : {y.quantile(0.75):.4f}")
print(f"  Max      : {y.max():.4f}")
print(f"  Skewness : {y.skew():.4f}")
print(f"  Kurtosis : {y.kurt():.4f}")
print(f"  Missing  : {y.isna().sum()}")

# --- Binary target using mean ---
y_bin = (y >= target_mean).astype(int)

print(f"\nBinary Target  (1 = y >= mean,  0 = y < mean):")
print(f"{'─'*40}")
print(f"  Class 0 : {(y_bin == 0).sum()}  ({(y_bin == 0).mean()*100:.2f}%)")
print(f"  Class 1 : {(y_bin == 1).sum()}  ({(y_bin == 1).mean()*100:.2f}%)")

# ============================================================
# 4. Cross-Validation Helper — effective 4 significant digits
# ============================================================
def cv_acc(model, X_sel, y_bin, cv=5):
    scores = cross_val_score(model, X_sel, y_bin, cv=cv, scoring='accuracy')
    mean_acc = np.mean(scores)
    # effective 4 significant digits
    from decimal import Decimal
    rounded = float(f"{mean_acc:.4g}")
    return rounded

# ============================================================
# 5. Feature Selection Functions
# ============================================================

# --- 5a. Random Forest Classifier ---
def select_rf(X, y_bin, k):
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X, y_bin)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    return importances.nlargest(k).index.tolist()

# --- 5b. XGBoost Classifier ---
def select_xgb(X, y_bin, k):
    xgb = XGBClassifier(random_state=42, verbosity=0)
    xgb.fit(X, y_bin)
    importances = pd.Series(xgb.feature_importances_, index=X.columns)
    return importances.nlargest(k).index.tolist()

# --- 5c. Logistic Regression ---
def select_lr(X, y_bin, k):
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X, y_bin)
    coef_abs = pd.Series(np.abs(lr.coef_[0]), index=X.columns)
    return coef_abs.nlargest(k).index.tolist()

# --- 5d. Feature Agglomeration ---
# FeatureAgglomeration clusters features.
# Score each feature by its own variance (no mean used).
# Return top-k features globally across all clusters by variance.
def select_fa(X, y_bin, k):
    fa = FeatureAgglomeration(n_clusters=k)
    fa.fit(X)
    labels = fa.labels_          # cluster label per feature (used for clustering only)
    feature_variances = X.var()  # score = individual feature variance, no mean
    return feature_variances.nlargest(k).index.tolist()

# --- 5e. HVGS — variance based ---
def select_hvgs(X, y_bin, k):
    return X.var().nlargest(k).index.tolist()

# --- 5f. Spearman's Correlation ---
def select_spearman(X, y_bin, k):
    corr_vals = {col: abs(spearmanr(X[col], y_bin)[0]) for col in X.columns}
    return pd.Series(corr_vals).nlargest(k).index.tolist()

# ============================================================
# 6. STEP 1 — Select Top 6 from FULL Dataset
# ============================================================
print("\n" + "="*60)
print("STEP 1: Select Top 6 Features from Full Dataset")
print("="*60)

top6_rf    = select_rf(X, y_bin, 6)
top6_xgb   = select_xgb(X, y_bin, 6)
top6_lr    = select_lr(X, y_bin, 6)
top6_fa    = select_fa(X, y_bin, 6)
top6_hvgs  = select_hvgs(X, y_bin, 6)
top6_spear = select_spearman(X, y_bin, 6)

print(f"RF Top6:       {top6_rf}")
print(f"XGB Top6:      {top6_xgb}")
print(f"LR Top6:       {top6_lr}")
print(f"FA Top6:       {top6_fa}")
print(f"HVGS Top6:     {top6_hvgs}")
print(f"Spearman Top6: {top6_spear}")

# ============================================================
# 7. STEP 2 — CV Accuracy with Top 6 Features
#    RF            → RandomForestClassifier
#    XGB           → XGBClassifier
#    LR            → LogisticRegression
#    FA, HVGS, Spearman → RandomForestClassifier
# ============================================================
print("\n" + "="*60)
print("STEP 2: Cross-Validation Accuracy with Top 6 Features")
print("="*60)

cv6_rf    = cv_acc(RandomForestClassifier(random_state=42),           X[top6_rf],    y_bin)
cv6_xgb   = cv_acc(XGBClassifier(random_state=42, verbosity=0),       X[top6_xgb],   y_bin)
cv6_lr    = cv_acc(LogisticRegression(max_iter=1000, random_state=42), X[top6_lr],    y_bin)
cv6_fa    = cv_acc(RandomForestClassifier(random_state=42),           X[top6_fa],    y_bin)
cv6_hvgs  = cv_acc(RandomForestClassifier(random_state=42),           X[top6_hvgs],  y_bin)
cv6_spear = cv_acc(RandomForestClassifier(random_state=42),           X[top6_spear], y_bin)

print(f"RF    CV6 Accuracy: {cv6_rf:.4g}")
print(f"XGB   CV6 Accuracy: {cv6_xgb:.4g}")
print(f"LR    CV6 Accuracy: {cv6_lr:.4g}")
print(f"FA    CV6 Accuracy: {cv6_fa:.4g}")
print(f"HVGS  CV6 Accuracy: {cv6_hvgs:.4g}")
print(f"Spear CV6 Accuracy: {cv6_spear:.4g}")

# ============================================================
# 8. STEP 3 — Remove Highest Feature → Reduced Dataset
# ============================================================
print("\n" + "="*60)
print("STEP 3: Remove Highest Feature → Reduced Dataset")
print("="*60)

highest_rf    = top6_rf[0]
highest_xgb   = top6_xgb[0]
highest_lr    = top6_lr[0]
highest_fa    = top6_fa[0]
highest_hvgs  = top6_hvgs[0]
highest_spear = top6_spear[0]

print(f"RF    highest removed: {highest_rf}")
print(f"XGB   highest removed: {highest_xgb}")
print(f"LR    highest removed: {highest_lr}")
print(f"FA    highest removed: {highest_fa}")
print(f"HVGS  highest removed: {highest_hvgs}")
print(f"Spear highest removed: {highest_spear}")

X_reduced_rf    = X[top6_rf].drop(columns=[highest_rf])
X_reduced_xgb   = X[top6_xgb].drop(columns=[highest_xgb])
X_reduced_lr    = X[top6_lr].drop(columns=[highest_lr])
X_reduced_fa    = X[top6_fa].drop(columns=[highest_fa])
X_reduced_hvgs  = X[top6_hvgs].drop(columns=[highest_hvgs])
X_reduced_spear = X[top6_spear].drop(columns=[highest_spear])

print(f"\nReduced shapes (all should be 5 columns):")
print(f"RF    : {X_reduced_rf.shape}")
print(f"XGB   : {X_reduced_xgb.shape}")
print(f"LR    : {X_reduced_lr.shape}")
print(f"FA    : {X_reduced_fa.shape}")
print(f"HVGS  : {X_reduced_hvgs.shape}")
print(f"Spear : {X_reduced_spear.shape}")

# ============================================================
# 9. STEP 4 — Re-select Top 5 from Reduced Dataset
# ============================================================
print("\n" + "="*60)
print("STEP 4: Re-select Top 5 from Reduced Dataset")
print("="*60)

top5_rf    = select_rf(X_reduced_rf,         y_bin, 5)
top5_xgb   = select_xgb(X_reduced_xgb,       y_bin, 5)
top5_lr    = select_lr(X_reduced_lr,          y_bin, 5)
top5_fa    = select_fa(X_reduced_fa,          y_bin, 5)
top5_hvgs  = select_hvgs(X_reduced_hvgs,      y_bin, 5)
top5_spear = select_spearman(X_reduced_spear, y_bin, 5)

print(f"RF Top5:       {top5_rf}")
print(f"XGB Top5:      {top5_xgb}")
print(f"LR Top5:       {top5_lr}")
print(f"FA Top5:       {top5_fa}")
print(f"HVGS Top5:     {top5_hvgs}")
print(f"Spearman Top5: {top5_spear}")

# ============================================================
# 10. Summary Table — 4 columns
#     Method | CV6 Accuracy | Top 6 Features | Top 5 Features
# ============================================================
def fmt(feat_list):
    return ', '.join(feat_list)

summary = pd.DataFrame({
    'Method'        : ['RF', 'XGB', 'LR', 'FA', 'HVGS', 'Spearman'],
    'CV6 Accuracy'  : [f"{cv6_rf:.4g}", f"{cv6_xgb:.4g}", f"{cv6_lr:.4g}",
                       f"{cv6_fa:.4g}", f"{cv6_hvgs:.4g}", f"{cv6_spear:.4g}"],
    'Top 6 Features': [fmt(top6_rf),   fmt(top6_xgb),   fmt(top6_lr),
                       fmt(top6_fa),   fmt(top6_hvgs),  fmt(top6_spear)],
    'Top 5 Features': [fmt(top5_rf),   fmt(top5_xgb),   fmt(top5_lr),
                       fmt(top5_fa),   fmt(top5_hvgs),  fmt(top5_spear)],
})

print("\n" + "="*60)
print("FINAL SUMMARY TABLE")
print("="*60)
print(summary.to_string(index=False))

summary.to_csv('result.csv', index=False)
print("\nSaved to result.csv")
