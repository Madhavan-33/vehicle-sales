# hierarchical_truck.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import seaborn as sns
import os

def show_hierarchical_truck(file_path=r"D:\dwam_project\truck\truck_sales.xlsx",
                            save_dir="hierarchical_output_truck"):
    """
    Perform hierarchical clustering on truck dataset.
    Returns:
        df: DataFrame with clusters and PCA coordinates
        fig1: Dendrogram figure
        fig2: PCA cluster figure
        output_path: Excel path with clustered data
        dendro_path: Dendrogram image path
        pca_path: PCA plot image path
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # -----------------------------
    # Step 1: Load dataset
    # -----------------------------
    data = pd.read_excel(file_path)

    # Step 2: Identify numeric and brand columns
    potential_numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = potential_numeric_cols if potential_numeric_cols else ['Price', 'Units_Sold']

    brand_col_candidates = [col for col in data.columns if any(x in col.lower() for x in ['brand','name','model'])]
    brand_col = brand_col_candidates[0] if brand_col_candidates else data.columns[0]

    # Step 3: Clean numeric-like text columns
    def extract_numeric(val):
        if isinstance(val, str):
            val = val.replace('km','').replace('L','').replace('₹','').replace(',','').replace('-', ' ')
            nums = [float(p) for p in val.split() if p.replace('.', '', 1).isdigit()]
            return np.mean(nums) if nums else np.nan
        return val

    for col in numeric_cols:
        data[col] = data[col].apply(extract_numeric)

    # Step 4: Drop missing numeric data
    df = data[[brand_col] + numeric_cols].dropna()

    # Step 5: Standardize numeric data
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[numeric_cols])

    # -----------------------------
    # Step 6: Dendrogram
    # -----------------------------
    linked = linkage(scaled, method='ward')
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=False, ax=ax1)
    ax1.set_title("Hierarchical Clustering Dendrogram (Truck Sales 2025)")
    ax1.set_xlabel("Data Points")
    ax1.set_ylabel("Euclidean Distance")
    dendro_path = os.path.join(save_dir, "truck_dendrogram.png")
    fig1.savefig(dendro_path, dpi=300)

    # Step 7: Determine best number of clusters
    silhouette_scores = {}
    for n in range(2, 9):
        model = AgglomerativeClustering(n_clusters=n, linkage='ward')
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        silhouette_scores[n] = score

    best_k = max(silhouette_scores, key=silhouette_scores.get)

    # Step 8: Final clustering
    cluster_model = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
    labels = cluster_model.fit_predict(scaled)
    df['Cluster'] = labels

    # Step 9: PCA for 2D visualization
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(scaled)
    df['PCA1'], df['PCA2'] = reduced[:, 0], reduced[:, 1]

    # Step 10: PCA cluster plot
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    palette = sns.color_palette("Set2", best_k)
    scatter = ax2.scatter(df['PCA1'], df['PCA2'], c=df['Cluster'], cmap='Set2', s=70, alpha=0.85)
    ax2.set_title("Hierarchical Clustering on Truck Sales Data (Auto-Optimized Clusters)")
    ax2.set_xlabel("Principal Component 1")
    ax2.set_ylabel("Principal Component 2")

    # Label one representative brand per cluster
    for cluster_id in sorted(df['Cluster'].unique()):
        subset = df[df['Cluster'] == cluster_id]
        rep = subset.sample(1, random_state=42).iloc[0]
        ax2.text(rep['PCA1'] + 0.05, rep['PCA2'] + 0.05,
                 f"Cluster {cluster_id}: {rep[brand_col]}",
                 fontsize=9, fontweight='bold', color=palette[cluster_id])

    pca_path = os.path.join(save_dir, "truck_hierarchical_pca.png")
    fig2.savefig(pca_path, dpi=300)

    # Step 11: Save clustered data
    output_path = os.path.join(save_dir, "clustered_truck_data_labeled.xlsx")
    df.to_excel(output_path, index=False)

    print("✅ Cluster distribution:\n", df['Cluster'].value_counts())
    print(f"📁 Excel saved to: {output_path}")
    print(f"🖼️ Dendrogram saved to: {dendro_path}")
    print(f"🖼️ PCA plot saved to: {pca_path}")

    return df, fig1, fig2, output_path, dendro_path, pca_path

# -----------------------------
# Test run
# -----------------------------
if __name__ == "__main__":
    show_hierarchical_truck()
