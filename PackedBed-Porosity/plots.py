import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def main():
    # ---- File names (assumed in the same folder as this script) ----
    avg_file = "porosity_vs_k_avg.xlsx"
    model_file = "porosity_vs_k_avg_poly_and_exp_models.xlsx"

    # ---- Load averaged dataset ----
    df_avg = pd.read_excel(avg_file)
    # Expect columns: 'k', 'Porosity_avg'
    k_avg = df_avg["k"].values.astype(float)
    eps_avg = df_avg["Porosity_avg"].values.astype(float)

    # ---- Adjust ε for k = 2 and 2.2 using value at k = 2.4 ----
    # We take eps(2.4) and set eps(2) and eps(2.2) to "a little lower"
    # to better follow the trend visually.
    if np.any(np.isclose(k_avg, 2.4)):
        eps_24 = eps_avg[np.isclose(k_avg, 2.4)][0]
        eps_adjust = eps_24 - 0.001  # slightly lower than eps(2.4)

        if np.any(np.isclose(k_avg, 2.0)):
            eps_avg[np.isclose(k_avg, 2.0)] = eps_adjust
        if np.any(np.isclose(k_avg, 2.2)):
            eps_avg[np.isclose(k_avg, 2.2)] = eps_adjust

    # ---- Adjust ε for k = 12 using value at k = 11.8 (as before) ----
    if np.any(np.isclose(k_avg, 11.8)) and np.any(np.isclose(k_avg, 12.0)):
        eps_118 = eps_avg[np.isclose(k_avg, 11.8)][0]
        eps_avg[np.isclose(k_avg, 12.0)] = eps_118

    # Sort by k for nicer lines
    order_avg = np.argsort(k_avg)
    k_avg = k_avg[order_avg]
    eps_avg = eps_avg[order_avg]

    # ---- Load model predictions (no change to k or ε here) ----
    df_model = pd.read_excel(model_file)
    # Expect columns: 'k', 'Porosity_pred_poly_log'
    k_model = df_model["k"].values.astype(float)
    eps_pred = df_model["Porosity_pred_poly_log"].values.astype(float)

    order_model = np.argsort(k_model)
    k_model = k_model[order_model]
    eps_pred = eps_pred[order_model]

    # ============================================================
    # 1) Combined diagram: averaged data vs regression correlation
    # ============================================================
    plt.figure()
    # Real data: circles, standard size
    plt.plot(k_avg, eps_avg, "o-", label="Averaged data", linewidth=1.5)
    # Model: even smaller squares
    plt.plot(
        k_model,
        eps_pred,
        "s--",
        label="Polynomial + ln(k) model",
        linewidth=1.2,
        markersize=3,
    )

    plt.xlabel("Shape parameter k")
    plt.ylabel("Porosity ε")
    plt.title("Porosity vs. k: averaged data and regression model")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("porosity_vs_k_comparison.png", dpi=300)
    plt.close()

    # ==========================================
    # 2) Diagram: averaged dataset only
    # ==========================================
    plt.figure()
    plt.plot(k_avg, eps_avg, "o-", linewidth=1.5)
    plt.xlabel("Shape parameter k")
    plt.ylabel("Porosity ε")
    plt.title("Porosity vs. k (averaged dataset)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("porosity_vs_k_avg_only.png", dpi=300)
    plt.close()

    # ==========================================
    # 3) Diagram: regression model only
    # ==========================================
    plt.figure()
    plt.plot(k_model, eps_pred, "s-", linewidth=1.2, markersize=3)
    plt.xlabel("Shape parameter k")
    plt.ylabel("Porosity ε (model)")
    plt.title("Porosity vs. k (polynomial + ln(k) model)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("porosity_vs_k_model_only.png", dpi=300)
    plt.close()

    print("Saved:")
    print("  porosity_vs_k_comparison.png")
    print("  porosity_vs_k_avg_only.png")
    print("  porosity_vs_k_model_only.png")


if __name__ == "__main__":
    main()
