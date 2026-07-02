# dbscan_bike_func.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def show_dbscan_bike(file_path="bike_2.xlsx", save_dir="dbscan_output"):
    """
    Perform DBSCAN clustering on bike dataset and save results.
    Returns:
        df_numeric: DataFrame with numeric columns + Cluster labels
        best_eps: EPS used for DBSCAN
        best_score: silhouette score
        kdist_fig: K-distance plot figure
        pca_fig: PCA cluster plot figure
        output_path: path to labeled CSV
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # -------------------------------
    # Step 1: Load dataset
    # -------------------------------
    df = pd.read_excel(file_path)
    print(f"✅ Dataset loaded successfully! Shape: {df.shape}")

    # -------------------------------
    # Step 2: Select numeric columns only
    # -------------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) == 0:
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    df_numeric = df[numeric_cols].copy()
    df_numeric = df_numeric.dropna(axis=0, thresh=int(0.6 * len(numeric_cols)))
    df_numeric.fillna(df_numeric.median(), inplace=True)
    print(f"✅ Numeric columns used: {numeric_cols}")
    print(f"✅ Clean numeric data shape: {df_numeric.shape}")

    if df_numeric.shape[0] == 0:
        raise ValueError("❌ No valid numeric rows for clustering after cleaning.")

    # -------------------------------
    # Step 3: Standardize data
    # -------------------------------
    scaler = StandardScaler()
    X = scaler.fit_transform(df_numeric)

    # -------------------------------
    # Step 4: Find optimal eps using k-distance plot
    # -------------------------------
    k = 4  # min_samples - 1
    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    distances = np.sort(distances[:, -1])
    eps_suggestion = np.percentile(distances, 90)
    if eps_suggestion <= 0:
        eps_suggestion = 0.1

    kdist_fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(distances)
    ax.axhline(y=eps_suggestion, color='r', linestyle='--', label=f"Suggested eps={eps_suggestion:.3f}")
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel(f"{k}-distance")
    ax.set_title("K-Distance Graph (use the knee point for eps)")
    ax.legend()
    ax.grid(True)

    kdist_plot_path = os.path.join(save_dir, "bike_kdistance_plot.png")
    kdist_fig.savefig(kdist_plot_path, dpi=300)

    # -------------------------------
    # Step 5: Tune eps for best silhouette score
    # -------------------------------
    min_samples = 4
    eps_values = np.linspace(eps_suggestion * 0.5, eps_suggestion * 1.5, 10)
    best_score, best_eps, best_labels = -1, eps_suggestion, None

    for eps in eps_values:
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        labels = db.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters >= 2:
            try:
                score = silhouette_score(X, labels)
                if score > best_score:
                    best_score, best_eps, best_labels = score, eps, labels
            except:
                continue

    if best_labels is None:
        db = DBSCAN(eps=eps_suggestion, min_samples=min_samples).fit(X)
        best_labels = db.labels_
        best_eps = eps_suggestion
        best_score = -1

    df_numeric['Cluster'] = best_labels

    # -------------------------------
    # Step 6: PCA visualization
    # -------------------------------
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    pca_fig, ax2 = plt.subplots(figsize=(7, 6))
    unique_labels = np.unique(best_labels)
    for label in unique_labels:
        mask = (best_labels == label)
        color = 'red' if label == -1 else plt.cm.tab10(int(label) % 10)
        label_text = "Noise" if label == -1 else f"Cluster {label}"
        ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], label=label_text, s=50, alpha=0.7, edgecolors='k')
    ax2.set_title(f"DBSCAN Clusters (eps={best_eps:.3f}, min_samples={min_samples})")
    ax2.set_xlabel("PCA 1")
    ax2.set_ylabel("PCA 2")
    ax2.legend()
    ax2.grid(True)

    pca_plot_path = os.path.join(save_dir, "bike_dbscan_plot.png")
    pca_fig.savefig(pca_plot_path, dpi=300)

    # -------------------------------
    # Step 7: Save labeled dataset
    # -------------------------------
    df_out = df.copy()
    df_out['Cluster'] = np.nan
    df_out.loc[df_numeric.index, 'Cluster'] = best_labels
    output_path = os.path.join(save_dir, "bike_dbscan_labeled.csv")
    df_out.to_csv(output_path, index=False)

    print(f"\n✅ Best eps: {best_eps:.4f}")
    print(f"✅ Silhouette Score: {best_score:.4f}")
    print(f"✅ Labeled dataset saved to: {output_path}")
    print(f"🖼️ K-Distance Plot: {kdist_plot_path}")
    print(f"🖼️ PCA Plot: {pca_plot_path}")

    return df_numeric, best_eps, best_score, kdist_fig, pca_fig, output_path, pca_plot_path


# -------------------------------
# TEST RUN
# -------------------------------
if __name__ == "__main__":
    show_dbscan_bike()
