import pandas as pd
import matplotlib.pyplot as plt

def show_car_graph(file_path):
    df = pd.read_excel(file_path)

    # ---------------------------
    # Graph 1: Brands and Models
    # ---------------------------
    df_unique = df[['Brand', 'Model']].drop_duplicates()
    brand_models = df_unique.groupby('Brand')['Model'].apply(list)

    fig1, ax1 = plt.subplots(figsize=(14, max(len(brand_models)*0.5, 6)))
    for i, (brand, models) in enumerate(brand_models.items()):
        ax1.barh(i, len(models), color='skyblue')
        ax1.text(0, i, ", ".join(models), va='center', fontsize=9)

    ax1.set_yticks(range(len(brand_models)))
    ax1.set_yticklabels(brand_models.index)
    ax1.set_xlabel("Number of Models")
    ax1.set_title("Cars - Brands and Their Models")
    plt.tight_layout()

    # ---------------------------
    # Graph 2: Month-wise sales per brand
    # ---------------------------
    df_unique_month = df[['Month', 'Brand', 'Units_Sold']].drop_duplicates(subset=['Month', 'Brand'])

    # Convert Month to ordered categorical (if months are names)
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    df_unique_month['Month'] = pd.Categorical(df_unique_month['Month'],
                                              categories=month_order, ordered=True)

    # Aggregate units sold per month per brand
    monthly_sales = df_unique_month.groupby(['Month', 'Brand'])['Units_Sold'].sum().reset_index()

    # Pivot table: Months as index, Brands as columns
    monthly_pivot = monthly_sales.pivot(index='Month', columns='Brand', values='Units_Sold').fillna(0)

    # Plot stacked bar chart for better readability
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    monthly_pivot.plot(kind='bar', stacked=True, ax=ax2, colormap='tab20')
    
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Units Sold")
    ax2.set_title("Month-wise Units Sold by Brand (Stacked)")
    ax2.legend(title="Brand", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig1, fig2
