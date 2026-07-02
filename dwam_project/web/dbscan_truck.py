# dbscan_truck_func.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def show_dbscan_truck(file_path="truck_sales.xlsx", save_dir="dbscan_output"):
    """
    Perform DBSCAN clustering on truck sales dataset and save results.
    Returns:
        df_numeric: DataFrame with numeric columns + Cluster labels
        best_eps: EPS used for DBSCAN
        best_score: Silhouette score
        kdist_fig: K-distance plot figure
        pca_fig: PCA cluster plot figure
        output_path: path to labeled Excel
        plot_path: path to cluster plot PNG
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # -------------------------------
    # STEP 1: LOAD DATA
    # -------------------------------
    xls = pd.ExcelFile(file_path, engine="openpyxl")
    df = pd.concat([xls.parse(sheet) for sheet in xls.sheet_names], ignore_index=True)
    print(f"✅ File loaded: {file_path} — Shape: {df.shape}")

    # -------------------------------
    # STEP 2: CLEAN + DETECT NUMERIC COLUMNS
    # -------------------------------
    numeric_candidates = {}
    for col in df.columns:
        cleaned = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=True)
            .str.replace("₹", "", regex=True)
            .str.replace("%", "", regex=True)
            .str.replace("[^0-9.\-]", "", regex=True)
        )
        numeric = pd.to_numeric(cleaned, errors="coerce")
        numeric_candidates[str(col)] = float(numeric.notna().mean())

    usable_cols = [col for col, ratio in numeric_candidates.items() if ratio >= 0.3]
    if not usable_cols:
        raise ValueError("❌ No usable numeric columns found for clustering.")

    df_numeric = df[usable_cols].copy()
    for col in df_numeric.columns:
        df_numeric[col] = pd.to_numeric(
            df_numeric[col]
            .astype(str)
            .str.replace(",", "", regex=True)
            .str.replace("₹", "", regex=True)
            .str.replace("%", "", regex=True)
            .str.replace("[^0-9.\-]", "", regex=True),
            errors="coerce"
        )

    df_numeric = df_numeric.dropna()
    print(f"\n✅ Clean numeric data shape: {df_numeric.shape}")

    # -------------------------------
    # STEP 3: SCALE + HANDLE EXTREMES
    # -------------------------------
    scaler = StandardScaler()
    X = scaler.fit_transform(df_numeric.values)
    X = np.clip(X, -10, 10)
    X = np.nan_to_num(X)

    # -------------------------------
    # STEP 4: FIND OPTIMAL EPS VALUE
    # -------------------------------
    k = 5
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, _ = nbrs.kneighbors(X)
    distances = np.sort(distances[:, -1])
    eps_suggestion = float(np.percentile(distances, 90))
    if eps_suggestion <= 0:
        eps_suggestion = 0.1

    kdist_fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(distances, color="blue")
    ax.axhline(y=eps_suggestion, color="red", linestyle="--", label=f"Suggested eps = {eps_suggestion:.3f}")
    ax.set_title("K-Distance Plot (Estimate eps)", fontsize=12, weight="bold")
    ax.set_xlabel("Points (sorted)")
    ax.set_ylabel("Distance to 5th neighbor")
    ax.legend()
    ax.grid(True)

    kdist_plot_path = os.path.join(save_dir, "Truck_KDistance_Plot.png")
    kdist_fig.savefig(kdist_plot_path, dpi=300)

    # -------------------------------
    # STEP 5: DBSCAN TUNING
    # -------------------------------
    eps_values = np.linspace(eps_suggestion * 0.5, eps_suggestion * 1.5, 10)
    best_eps, best_score, best_labels = eps_suggestion, -1, None

    for eps in eps_values:
        eps = max(eps, 0.1)
        db = DBSCAN(eps=eps, min_samples=5).fit(X)
        labels = db.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters >= 2:
            try:
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score, best_eps, best_labels = score, eps, labels.copy()
            except:
                continue

    if best_labels is None:
        db = DBSCAN(eps=max(eps_suggestion, 0.1), min_samples=5).fit(X)
        best_labels = db.labels_
        best_eps = max(eps_suggestion, 0.1)

    df_numeric["Cluster"] = best_labels

    # -------------------------------
    # STEP 6: VISUALIZATION
    # -------------------------------
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X)

    pca_fig, ax2 = plt.subplots(figsize=(9, 7))
    unique_labels = np.unique(best_labels)
    colors = plt.colormaps.get_cmap("tab10")

    for label in unique_labels:
        mask = best_labels == label
        color = "red" if label == -1 else colors(int(label) % 10)
        label_text = "Noise / Outliers" if label == -1 else f"Cluster {label}"
        ax2.scatter(pca_data[mask, 0], pca_data[mask, 1], color=color, s=70, edgecolors="k", label=label_text)

    ax2.set_title("Truck Sales 2025 — DBSCAN Clustering Results", fontsize=14, weight="bold")
    ax2.set_xlabel("Simplified X (PCA Component 1)")
    ax2.set_ylabel("Simplified Y (PCA Component 2)")
    ax2.legend()
    ax2.grid(True)

    plot_path = os.path.join(save_dir, "Truck_Sales_DBSCAN_Plot.png")
    pca_fig.savefig(plot_path, dpi=300)

    # -------------------------------
    # STEP 7: SUMMARY + SAVE RESULTS
    # -------------------------------
    output_path = os.path.join(save_dir, "Truck_Sales_DBSCAN_Result.xlsx")
    df_numeric.to_excel(output_path, index=False)

    n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
    print(f"\n✅ Best eps used: {best_eps:.4f}")
    print(f"✅ Total clusters found: {n_clusters}")
    print(f"✅ Silhouette score: {best_score:.4f}")
    print(f"\n📁 Excel result saved to: {output_path}")
    print(f"🖼️ Cluster plot saved to: {plot_path}")
    print("\n💬 Explanation:")
    print("• Each color = a group of similar truck sales records.")
    print("• Red points = outliers (unusual truck sales data).")
    print("• eps (closeness threshold) was automatically adjusted for your dataset.")

    return df_numeric, best_eps, best_score, kdist_fig, pca_fig, output_path, plot_path


# -------------------------------
# TEST RUN
# -------------------------------
if __name__ == "__main__":
    show_dbscan_truck()
