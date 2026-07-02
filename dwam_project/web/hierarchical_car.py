# hierarchical_car.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import os

def show_hierarchical_car(file_path="car-2.xlsx", save_dir="hierarchical_output", n_clusters=4):
    """
    Perform hierarchical clustering on car dataset.
    Returns:
        df: original DataFrame with numeric columns + Cluster + PCA
        fig1: dendrogram figure
        fig2: PCA cluster plot figure
        output_path: path to labeled Excel
        dendro_path: saved dendrogram path
        pca_path: saved PCA plot path
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ File not found: {file_path}")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # -------------------------------
    # STEP 1: LOAD DATA
    # -------------------------------
    data = pd.read_excel(file_path)
    numeric_cols = ['Units_Sold', 'Horsepower', 'Top_Speed', 'Price']
    brand_col = 'Brand'

    # -------------------------------
    # STEP 2: EXTRACT NUMERIC
    # -------------------------------
    def extract_numeric(val):
        if isinstance(val, str):
            val = val.replace('km/h', '').replace('L', '').replace('₹', '')
            parts = val.replace(',', '').split('-')
            nums = [float(p.strip()) for p in parts if p.strip().replace('.', '', 1).isdigit()]
            return np.mean(nums) if nums else np.nan
        return val

    for col in numeric_cols:
        data[col] = data[col].apply(extract_numeric)

    df = data[[brand_col] + numeric_cols].dropna()

    # -------------------------------
    # STEP 3: STANDARDIZE
    # -------------------------------
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[numeric_cols])

    # -------------------------------
    # STEP 4: HIERARCHICAL CLUSTERING
    # -------------------------------
    linked = linkage(scaled, method='ward')

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=False, ax=ax1)
    ax1.set_title("Hierarchical Clustering Dendrogram")
    ax1.set_xlabel("Data Points")
    ax1.set_ylabel("Euclidean Distance")
    dendro_path = os.path.join(save_dir, "car_dendrogram.png")
    fig1.savefig(dendro_path, dpi=300)

    # -------------------------------
    # STEP 5: AGGLOMERATIVE CLUSTERING
    # -------------------------------
    cluster_model = AgglomerativeClustering(n_clusters=n_clusters, metric='euclidean', linkage='ward')
    labels = cluster_model.fit_predict(scaled)
    df['Cluster'] = labels

    # -------------------------------
    # STEP 6: PCA VISUALIZATION
    # -------------------------------
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(scaled)
    df['PCA1'], df['PCA2'] = reduced[:, 0], reduced[:, 1]

    fig2, ax2 = plt.subplots(figsize=(10, 7))
    scatter = ax2.scatter(df['PCA1'], df['PCA2'], c=df['Cluster'], cmap='viridis', s=60)
    ax2.set_title("Hierarchical Clustering (Labeled by Representative Brand)")
    ax2.set_xlabel("Principal Component 1")
    ax2.set_ylabel("Principal Component 2")

    # Add one representative brand per cluster
    for cluster_id in sorted(df['Cluster'].unique()):
        subset = df[df['Cluster'] == cluster_id]
        rep = subset.sample(1, random_state=42).iloc[0]
        ax2.text(rep['PCA1'] + 0.05, rep['PCA2'] + 0.05, 
                 f"Cluster {cluster_id}: {rep['Brand']}", fontsize=9, fontweight='bold')
    
    fig2.colorbar(scatter, ax=ax2, label='Cluster')
    pca_path = os.path.join(save_dir, "car_hierarchical_pca.png")
    fig2.savefig(pca_path, dpi=300)

    # -------------------------------
    # STEP 7: SAVE DATA
    # -------------------------------
    output_path = os.path.join(save_dir, "clustered_car_data_labeled.xlsx")
    df.to_excel(output_path, index=False)

    print("✅ Cluster distribution:\n", df['Cluster'].value_counts())
    print(f"📁 Excel saved to: {output_path}")
    print(f"🖼️ Dendrogram saved to: {dendro_path}")
    print(f"🖼️ PCA plot saved to: {pca_path}")

    return df, fig1, fig2, output_path, dendro_path, pca_path


# -------------------------------
# TEST RUN
# -------------------------------
if __name__ == "__main__":
    df, fig1, fig2, output_path, dendro_path, pca_path = show_hierarchical_car()
