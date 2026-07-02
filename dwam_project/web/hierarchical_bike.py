# hierarchical_bike.py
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

def show_hierarchical_bike(file_path="bike_2.xlsx", save_dir="hierarchical_output"):
    """
    Perform hierarchical clustering on bike dataset with optimal clusters.
    Returns:
        df: DataFrame with numeric columns + Cluster + PCA
        fig1: dendrogram figure
        fig2: PCA cluster plot figure
        output_path: Excel file path
        dendro_path: dendrogram image path
        pca_path: PCA plot image path
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Load dataset
    data = pd.read_excel(file_path)
    
    # Identify numeric columns
    potential_numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = potential_numeric_cols if potential_numeric_cols else ['Price']
    
    # Identify brand column
    brand_col_candidates = [col for col in data.columns if any(x in col.lower() for x in ['brand', 'name', 'model'])]
    brand_col = brand_col_candidates[0] if brand_col_candidates else data.columns[0]
    
    # Clean numeric-like columns
    def extract_numeric(val):
        if isinstance(val, str):
            val = (val.replace('cc', '').replace('kmpl', '').replace('bhp', '')
                      .replace('Lakh', '').replace('₹', '').replace(',', '').replace('-', ' '))
            nums = [float(p) for p in val.split() if p.replace('.', '', 1).isdigit()]
            return np.mean(nums) if nums else np.nan
        return val

    for col in numeric_cols:
        data[col] = data[col].apply(extract_numeric)
    
    df = data[[brand_col] + numeric_cols].dropna()
    
    # Standardize numeric data
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[numeric_cols])
    
    # Dendrogram
    linked = linkage(scaled, method='ward')
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=False, ax=ax1)
    ax1.set_title("Hierarchical Clustering Dendrogram")
    ax1.set_xlabel("Data Points")
    ax1.set_ylabel("Euclidean Distance")
    dendro_path = os.path.join(save_dir, "bike_dendrogram.png")
    fig1.savefig(dendro_path, dpi=300)
    
    # Determine optimal clusters
    silhouette_scores = {}
    for n in range(2, 8):
        model = AgglomerativeClustering(n_clusters=n, linkage='ward')
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        silhouette_scores[n] = score
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    
    # Agglomerative clustering
    cluster_model = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
    labels = cluster_model.fit_predict(scaled)
    df['Cluster'] = labels
    
    # PCA reduction
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(scaled)
    df['PCA1'], df['PCA2'] = reduced[:, 0], reduced[:, 1]
    
    # PCA cluster plot
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    palette = sns.color_palette("tab10", best_k)
    sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette=palette, s=70, alpha=0.8, ax=ax2)
    ax2.set_title("Hierarchical Clustering on Bike Data (Optimized Clusters)")
    ax2.set_xlabel("Principal Component 1")
    ax2.set_ylabel("Principal Component 2")
    
    # Label one representative brand per cluster
    for cluster_id in sorted(df['Cluster'].unique()):
        subset = df[df['Cluster'] == cluster_id]
        rep = subset.sample(1, random_state=42).iloc[0]
        ax2.text(rep['PCA1'] + 0.05, rep['PCA2'] + 0.05,
                 f"Cluster {cluster_id}: {rep[brand_col]}", fontsize=9, fontweight='bold')
    
    pca_path = os.path.join(save_dir, "bike_hierarchical_pca.png")
    fig2.savefig(pca_path, dpi=300)
    
    # Save Excel
    output_path = os.path.join(save_dir, "optimized_bike_clusters.xlsx")
    df.to_excel(output_path, index=False)
    
    print("✅ Cluster distribution:\n", df['Cluster'].value_counts())
    print(f"📁 Excel saved to: {output_path}")
    print(f"🖼️ Dendrogram saved to: {dendro_path}")
    print(f"🖼️ PCA plot saved to: {pca_path}")
    
    return df, fig1, fig2, output_path, dendro_path, pca_path


# -----------------------------
# TEST RUN
# -----------------------------
if __name__ == "__main__":
    show_hierarchical_bike()
