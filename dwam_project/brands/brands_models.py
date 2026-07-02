import pandas as pd
import matplotlib.pyplot as plt

# ----------------------- FUNCTION TO PROCESS AND PLOT -----------------------
def process_and_plot(file_path, category_name, brand_col='Brand'):
    """
    Reads Excel/CSV file, removes duplicate Brand–Model combinations,
    and plots a horizontal bar chart with model names.
    """
    # Load file
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)
    
    # Remove duplicates
    df_unique = df[[brand_col, 'Model']].drop_duplicates()
    
    # Group models by Brand/Manufacturer
    grouped = df_unique.groupby(brand_col)['Model'].apply(list)
    
    # Plot Horizontal Bar with model names
    plt.figure(figsize=(14, len(grouped)*0.5))
    for i, (brand, models) in enumerate(grouped.items()):
        plt.barh(i, len(models), color='lightgreen' if category_name != 'Trucks' else 'lightgreen')
        plt.text(0, i, ", ".join(models), va='center', fontsize=9)
    
    plt.yticks(range(len(grouped)), grouped.index)
    plt.xlabel("Number of Models")
    plt.title(f"{category_name} - {brand_col}s and Their Models")
    plt.tight_layout()
    plt.show()

# ----------------------- FILE PATHS -----------------------
car_file = r"D:\dwam_project\car\car-2.xlsx"
bike_file = r"D:\dwam_project\bike\bike_2.xlsx"
truck_file = r"D:\dwam_project\truck\truck_sales.xlsx"

# ----------------------- RUN FUNCTION FOR EACH CATEGORY -----------------------
process_and_plot(car_file, "Cars", brand_col='Brand')
process_and_plot(bike_file, "Bikes", brand_col='Manufacturer')
process_and_plot(truck_file, "Trucks", brand_col='Brand')
