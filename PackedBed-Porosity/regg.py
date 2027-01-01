import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============ SETTINGS ============
EXCEL_PATH = "porosity_vs_k_avg.xlsx"
K_COL      = "k"
TARGET_COL = "Porosity_avg"

EXCLUDE_K  = [2.2]            # k values to ignore in training
DEGREES    = [1, 2, 3, 4, 5]
N_SPLITS   = 5

OUT_PATH   = "porosity_vs_k_avg_poly_and_exp_models.xlsx"
# ==================================


def build_poly_log_features(k, degree):
    """
    Features for Model 1:
        [1, k, k^2, ..., k^degree, ln(k)]
    """
    k = np.asarray(k, dtype=float).reshape(-1, 1)
    if np.any(k <= 0):
        raise ValueError("All k must be > 0 to use ln(k).")

    poly = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly.fit_transform(k)          # 1, k, ..., k^degree
    ln_k = np.log(k)                        # extra column
    X = np.hstack([X_poly, ln_k])           # [poly, ln(k)]
    return X, poly


def build_poly_features(k, degree):
    """
    Features for Model 2:
        [1, k, k^2, ..., k^degree]
    """
    k = np.asarray(k, dtype=float).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly.fit_transform(k)
    return X_poly, poly


def main():
    # ---- Load data ----
    df = pd.read_excel(EXCEL_PATH)
    print("Columns in file:", list(df.columns))

    for c in [K_COL, TARGET_COL]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in Excel file.")

    k_all = df[K_COL].values.astype(float)
    y_all = df[TARGET_COL].values.astype(float)

    # ---- Filter training rows ----
    before = len(df)
    df_train = df[~df[K_COL].isin(EXCLUDE_K)].copy()
    after = len(df_train)
    print(f"Dropped {before - after} rows with k in {EXCLUDE_K}. Remaining (train): {after}")

    k_train = df_train[K_COL].values.astype(float)
    y_train = df_train[TARGET_COL].values.astype(float)

    if np.any(y_train <= 0):
        raise ValueError("Porosity must be > 0 for any exp/ln(ε) transforms.")

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    # =====================================================================
    # MODEL 1: ε(k) = c0 + c1 k + ... + c_n k^n + c_ln ln(k)
    # =====================================================================
    print("\n=== MODEL 1: ε(k) = poly(k) + c_ln·ln(k) ===")

    best_deg_1 = None
    best_cv_mae_1 = np.inf
    best_cv_r2_1  = None
    best_model_1  = None
    best_poly_1   = None

    for deg in DEGREES:
        maes = []
        r2s  = []

        for train_idx, test_idx in kf.split(k_train):
            k_tr = k_train[train_idx]
            y_tr = y_train[train_idx]
            k_te = k_train[test_idx]
            y_te = y_train[test_idx]

            X_tr, _ = build_poly_log_features(k_tr, degree=deg)
            X_te, _ = build_poly_log_features(k_te, degree=deg)

            model = LinearRegression(fit_intercept=False)  # bias term is in k^0
            model.fit(X_tr, y_tr)

            y_pred = model.predict(X_te)
            maes.append(mean_absolute_error(y_te, y_pred))
            r2s.append(r2_score(y_te, y_pred))

        cv_mae = np.mean(maes)
        cv_r2  = np.mean(r2s)
        print(f"[M1] degree={deg} | CV-MAE={cv_mae:.6f} | CV-R2={cv_r2:.4f}")

        if cv_mae < best_cv_mae_1:
            best_cv_mae_1 = cv_mae
            best_cv_r2_1  = cv_r2
            best_deg_1    = deg
            best_model_1  = LinearRegression(fit_intercept=False)
            best_poly_1   = PolynomialFeatures(degree=deg, include_bias=True)

    print(f"\nBest MODEL 1 degree: {best_deg_1} "
          f"(CV-MAE={best_cv_mae_1:.6f}, CV-R2={best_cv_r2_1:.4f})")

    # Fit MODEL 1 on all train data with best degree
    poly_1 = best_poly_1
    X_poly_train_1 = poly_1.fit_transform(k_train.reshape(-1, 1))
    ln_k_train = np.log(k_train).reshape(-1, 1)
    X_train_1 = np.hstack([X_poly_train_1, ln_k_train])

    best_model_1.fit(X_train_1, y_train)
    y_train_pred_1 = best_model_1.predict(X_train_1)

    mae_1  = mean_absolute_error(y_train, y_train_pred_1)
    rmse_1 = np.sqrt(mean_squared_error(y_train, y_train_pred_1))
    r2_1   = r2_score(y_train, y_train_pred_1)

    print("\n=== MODEL 1 (train performance) ===")
    print(f"MAE  = {mae_1:.6f}")
    print(f"RMSE = {rmse_1:.6f}")
    print(f"R2   = {r2_1:.4f}")

    # Equation for MODEL 1
    coefs_1 = best_model_1.coef_.ravel()
    print("\nMODEL 1 correlation:")
    terms_1 = []
    # coefs_1 = [c0, c1, ..., c_deg, c_ln]
    for power, c in enumerate(coefs_1[:-1]):  # all but ln(k)
        if power == 0:
            terms_1.append(f"{c:.10f}")
        else:
            sign = " + " if c >= 0 else " - "
            terms_1.append(f"{sign}{abs(c):.10f}·k^{power}")
    c_ln = coefs_1[-1]
    sign_ln = " + " if c_ln >= 0 else " - "
    terms_1.append(f"{sign_ln}{abs(c_ln):.10f}·ln(k)")
    eq_1 = "ε(k) ≈ " + "".join(terms_1)
    print(eq_1)

    # Predictions for ALL k (MODEL 1)
    X_poly_all_1 = poly_1.transform(k_all.reshape(-1, 1))
    ln_k_all = np.log(k_all).reshape(-1, 1)
    X_all_1 = np.hstack([X_poly_all_1, ln_k_all])
    y_pred_all_1 = best_model_1.predict(X_all_1)

    # =====================================================================
    # MODEL 2: exp(ε(k)) ≈ d0 + d1 k + ... + d_n k^n
    # =====================================================================
    print("\n=== MODEL 2: exp(ε(k)) ≈ polynomial in k ===")

    best_deg_2 = None
    best_cv_mae_2 = np.inf
    best_cv_r2_2  = None
    best_model_2  = None
    best_poly_2   = None

    for deg in DEGREES:
        maes = []
        r2s  = []

        for train_idx, test_idx in kf.split(k_train):
            k_tr = k_train[train_idx]
            y_tr = y_train[train_idx]
            k_te = k_train[test_idx]
            y_te = y_train[test_idx]

            X_tr, _ = build_poly_features(k_tr, degree=deg)
            X_te, _ = build_poly_features(k_te, degree=deg)

            y_tr_exp = np.exp(y_tr)

            model = LinearRegression(fit_intercept=False)
            model.fit(X_tr, y_tr_exp)

            y_pred_exp = model.predict(X_te)
            y_pred_exp_clipped = np.clip(y_pred_exp, 1e-12, None)
            y_pred_eps = np.log(y_pred_exp_clipped)

            maes.append(mean_absolute_error(y_te, y_pred_eps))
            r2s.append(r2_score(y_te, y_pred_eps))

        cv_mae = np.mean(maes)
        cv_r2  = np.mean(r2s)
        print(f"[M2] degree={deg} | CV-MAE={cv_mae:.6f} | CV-R2={cv_r2:.4f}")

        if cv_mae < best_cv_mae_2:
            best_cv_mae_2 = cv_mae
            best_cv_r2_2  = cv_r2
            best_deg_2    = deg
            best_model_2  = LinearRegression(fit_intercept=False)
            best_poly_2   = PolynomialFeatures(degree=deg, include_bias=True)

    print(f"\nBest MODEL 2 degree: {best_deg_2} "
          f"(CV-MAE={best_cv_mae_2:.6f}, CV-R2={best_cv_r2_2:.4f})")

    # Fit MODEL 2 on all train data with best degree
    poly_2 = best_poly_2
    X_train_2, _ = build_poly_features(k_train, degree=best_deg_2)

    y_train_exp_2 = np.exp(y_train)
    best_model_2.fit(X_train_2, y_train_exp_2)

    y_train_pred_exp_2 = best_model_2.predict(X_train_2)
    y_train_pred_exp_2_clipped = np.clip(y_train_pred_exp_2, 1e-12, None)
    y_train_pred_eps_2 = np.log(y_train_pred_exp_2_clipped)

    mae_2  = mean_absolute_error(y_train, y_train_pred_eps_2)
    rmse_2 = np.sqrt(mean_squared_error(y_train, y_train_pred_eps_2))
    r2_2   = r2_score(y_train, y_train_pred_eps_2)

    print("\n=== MODEL 2 (train performance, ε-space) ===")
    print(f"MAE  = {mae_2:.6f}")
    print(f"RMSE = {rmse_2:.6f}")
    print(f"R2   = {r2_2:.4f}")

    # Equation for MODEL 2 in exp(ε)-space
    coefs_2 = best_model_2.coef_.ravel()
    print("\nMODEL 2 correlation (for exp(ε(k))):")
    terms_2 = []
    for power, c in enumerate(coefs_2):
        if power == 0:
            terms_2.append(f"{c:.10f}")
        else:
            sign = " + " if c >= 0 else " - "
            terms_2.append(f"{sign}{abs(c):.10f}·k^{power}")
    eq_2 = "exp(ε(k)) ≈ " + "".join(terms_2)
    print(eq_2)

    # Predictions for ALL k (MODEL 2)
    X_all_2, _ = build_poly_features(k_all, degree=best_deg_2)
    y_pred_exp_all_2 = best_model_2.predict(X_all_2)
    y_pred_exp_all_2_clipped = np.clip(y_pred_exp_all_2, 1e-12, None)
    y_pred_all_2 = np.log(y_pred_exp_all_2_clipped)

    # ---- Save predictions to Excel ----
    df_out = df.copy()
    df_out["Porosity_pred_poly_log"]  = y_pred_all_1
    df_out["Porosity_pred_exp_poly"]  = y_pred_all_2

    df_out.to_excel(OUT_PATH, index=False)
    print(f"\nSaved predictions for both models to: {OUT_PATH}")


if __name__ == "__main__":
    main()
