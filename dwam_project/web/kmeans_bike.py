import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Helper: Convert Price
# ---------------------------
def convert_price(value):
    if pd.isna(value):
        return np.nan
    s = str(value).replace(',', '').strip()
    nums = re.findall(r'[\d.]+', s)
    if not nums:
        return np.nan
    val = (float(nums[0]) + float(nums[-1])) / 2 if '-' in s and len(nums) > 1 else float(nums[0])
    if 'Cr' in s or 'cr' in s:
        val *= 1e7
    elif 'L' in s or 'l' in s:
        val *= 1e5
    return val

# ---------------------------
# Main function
# ---------------------------
def show_kmeans_bike(file_path):
    # 1️⃣ Load Data
    df = pd.read_excel(file_path)

    required = ['Manufacturer', 'Model', 'Engine Capacity (cc)', 'Price (INR)']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # 2️⃣ Cleaning
    df['Cleaned_Price'] = df['Price (INR)'].apply(convert_price)
    df['Cleaned_EngineCC'] = pd.to_numeric(df['Engine Capacity (cc)'], errors='coerce')
    df = df.dropna(subset=['Cleaned_Price', 'Cleaned_EngineCC']).reset_index(drop=True)

    # 3️⃣ K-Means
    X = df[['Cleaned_EngineCC', 'Cleaned_Price']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=20, max_iter=500)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    centroids_unscaled = scaler.inverse_transform(kmeans.cluster_centers_)

    mean_price = df.groupby('Cluster')['Cleaned_Price'].mean().sort_values()
    order = mean_price.index.tolist()
    label_map = {order[0]: 'Budget', order[1]: 'Mid-Range', order[2]: 'Premium'}
    df['Category'] = df['Cluster'].map(label_map)

    # 4️⃣ Best model per manufacturer per category
    best_models = []
    for (manu, cat), group in df.groupby(['Manufacturer', 'Category']):
        idx = group.index.to_numpy()
        points = X_scaled[idx]
        centers_local = kmeans.cluster_centers_[group['Cluster'].values]
        distances = np.linalg.norm(points - centers_local, axis=1)
        best_idx = idx[np.argmin(distances)]
        best_models.append(df.loc[best_idx])
    best_df = pd.DataFrame(best_models).reset_index(drop=True)

    # ---------------------------
    # Plot 1: Scatter with clusters & best models
    # ---------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    colors = {'Budget': 'skyblue', 'Mid-Range': 'orange', 'Premium': 'green'}
    for cat, col in colors.items():
        sub = df[df['Category'] == cat]
        ax1.scatter(sub['Cleaned_EngineCC'], sub['Cleaned_Price']/1e5, label=cat, alpha=0.6, s=40, color=col)

    ax1.scatter(best_df['Cleaned_EngineCC'], best_df['Cleaned_Price']/1e5,
                color='red', s=140, marker='*', edgecolor='black', label='Best Model')

    ax1.scatter(centroids_unscaled[:, 0], centroids_unscaled[:, 1]/1e5,
                marker='X', s=300, edgecolor='black', facecolors='yellow', linewidth=1.2, label='Centroid')

    ax1.set_title("Engine Capacity (cc) vs Price (₹ Lakhs) — Bike Clusters")
    ax1.set_xlabel("Engine Capacity (cc)")
    ax1.set_ylabel("Price (₹ Lakhs)")
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.legend()
    plt.tight_layout()

    # ---------------------------
    # Plot 2: Unique model count per category
    # ---------------------------
    df_unique = df[['Manufacturer', 'Model', 'Category']].drop_duplicates(subset=['Manufacturer', 'Model']).reset_index(drop=True)
    counts = df_unique['Category'].value_counts().reindex(['Budget', 'Mid-Range', 'Premium']).fillna(0).astype(int)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars = ax2.bar(counts.index, counts.values, color=['skyblue', 'orange', 'lightgreen'], edgecolor='black')
    ax2.set_title("Unique Models per Category")
    ax2.set_xlabel("Category")
    ax2.set_ylabel("Number of Unique Models")
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, str(int(bar.get_height())), ha='center', va='bottom', fontsize=11)
    ax2.grid(alpha=0.3, axis='y')
    plt.tight_layout()

    # ---------------------------
    # Plot 3: Best bike per manufacturer per category
    # ---------------------------
    cats = ['Budget', 'Mid-Range', 'Premium']
    fig3, axes = plt.subplots(nrows=len(cats), ncols=1, figsize=(10, 3*len(cats)), constrained_layout=True)
    for i, cat in enumerate(cats):
        ax = axes[i]
        sub = best_df[best_df['Category'] == cat][['Manufacturer','Model','Cleaned_Price']]
        if sub.empty:
            ax.text(0.5,0.5,"(none)",ha='center',va='center',fontsize=11)
            ax.axis('off')
            continue
        sub = sub.sort_values('Cleaned_Price', ascending=False)
        labels = [f"{r['Manufacturer']} - {r['Model']}" for _, r in sub.iterrows()]
        prices = sub['Cleaned_Price']/1e5
        bars = ax.barh(labels, prices, color=['skyblue','orange','lightgreen'][i], edgecolor='black')
        ax.bar_label(bars, labels=[f"{p:.2f} L" for p in prices], fontsize=9, padding=3)
        ax.set_title(f"{cat} — Best Bike per Manufacturer ({len(sub)})", fontsize=11, loc='left')
        ax.set_xlabel("Price (₹ Lakhs)")
        ax.invert_yaxis()
        ax.grid(alpha=0.3, axis='x', linestyle='--')

    plt.suptitle("🏍️ Best Bike per Manufacturer — Grouped by Category", fontsize=14)
    plt.tight_layout()

    return fig1, fig2, fig3
