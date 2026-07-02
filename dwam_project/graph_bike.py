import pandas as pd
import matplotlib.pyplot as plt

def show_bike_graph(file_path, show_models=True):
    df = pd.read_excel(file_path)
    
    # ---------------------------
    # Graph 1: Manufacturers and Models
    # ---------------------------
    df_unique = df[['Manufacturer', 'Model']].drop_duplicates()
    brand_models = df_unique.groupby('Manufacturer')['Model'].apply(list)

    fig1, ax1 = plt.subplots(figsize=(14, max(len(brand_models)*0.6, 6)))
    ax1.barh(brand_models.index, brand_models.apply(len), color='lightgreen')
    if show_models:
        for i, (brand, models) in enumerate(brand_models.items()):
            text = ", ".join(models[:5])
            if len(models) > 5:
                text += ", ..."
            ax1.text(len(models)+0.1, i, text, va='center', fontsize=8, ha='left')
    ax1.set_xlabel("Number of Models", fontsize=12)
    ax1.set_title("Bikes - Manufacturers and Their Models", fontsize=14)
    plt.tight_layout()

    # ---------------------------
    # Graph 2: Total Units Sold per Manufacturer
    # ---------------------------
    if 'Sales Volume' in df.columns:
        sales_per_brand = df.groupby('Manufacturer')['Sales Volume'].sum().sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.bar(sales_per_brand.index, sales_per_brand.values, color='lightcoral')
        ax2.set_xlabel("Manufacturer")
        ax2.set_ylabel("Total Units Sold")
        ax2.set_title("Total Bike Units Sold by Manufacturer")
        plt.xticks(rotation=45)
        plt.tight_layout()
    else:
        # Placeholder if no Sales Volume column
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.text(0.5, 0.5, "No Sales Volume data available", ha='center', va='center', fontsize=14)
        ax2.axis('off')

    plt.show()
    return fig1, fig2
