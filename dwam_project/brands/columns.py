import pandas as pd

# -------------------------------------------------------
# Function to read numeric columns count + row count
# -------------------------------------------------------
def read_numeric_columns(file_path, dataset_name):
    print("\n===============================================")
    print(f" Dataset Summary: {dataset_name}")
    print("===============================================\n")

    try:
        df = pd.read_excel(file_path)

        # Total rows and cols
        total_rows = df.shape[0]
        total_cols = df.shape[1]

        # Numeric column count
        numeric_cols = df.select_dtypes(include='number').shape[1]

        print(f"Total Rows: {total_rows}")
        print(f"Total Columns: {total_cols}")
        print(f"Numeric Columns: {numeric_cols}")

    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

# -------------------------------------------------------
# Main Execution
# -------------------------------------------------------
if __name__ == "__main__":
    # Bike dataset
    read_numeric_columns("bike_2.xlsx", "Bike")

    # Car dataset
    read_numeric_columns("car-2.xlsx", "Car")

    # Truck dataset
    read_numeric_columns("truck_sales.xlsx", "Truck")
