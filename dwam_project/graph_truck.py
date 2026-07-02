import pandas as pd
import matplotlib.pyplot as plt

def show_truck_graph(file_path):
    df = pd.read_excel(file_path)
    
    # ---------------------------
    # Graph 1: Brands and Models
    # ---------------------------
    df_unique = df[['Brand', 'Model']].drop_duplicates()
    brand_models = df_unique.groupby('Brand')['Model'].apply(list)

    fig1, ax1 = plt.subplots(figsize=(14, max(len(brand_models)*0.5, 6)))
    for i, (brand, models) in enumerate(brand_models.items()):
        ax1.barh(i, len(models), color='orange')
        ax1.text(0, i, ", ".join(models), va='center', fontsize=9)

    ax1.set_yticks(range(len(brand_models)))
    ax1.set_yticklabels(brand_models.index)
    ax1.set_xlabel("Number of Models")
    ax1.set_title("Trucks - Brands and Their Models")
    plt.tight_layout()

    # ---------------------------
    # Graph 2: Total Units Sold per Brand
    # ---------------------------
    if 'Units_Sold' in df.columns:
        sales_per_brand = df.groupby('Brand')['Units_Sold'].sum().sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.bar(sales_per_brand.index, sales_per_brand.values, color='lightcoral')
        ax2.set_xlabel("Brand")
        ax2.set_ylabel("Total Units Sold")
        ax2.set_title("Total Truck Sales by Brand")
        plt.xticks(rotation=45)
        plt.tight_layout()
    else:
        # Placeholder if no Units_Sold column
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.text(0.5, 0.5, "No Units_Sold data available", ha='center', va='center', fontsize=14)
        ax2.axis('off')

    plt.show()
    return fig1, fig2
