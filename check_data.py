
import pandas as pd
import os

# Dataset path
file_path = "data/online+retail+ii/online_retail_II.xlsx"

# Check dataset availability
if os.path.exists(file_path):

    print("Dataset found successfully!")

    # Read Excel sheets
    excel = pd.ExcelFile(file_path)

    print("\nAvailable Sheets:")
    print(excel.sheet_names)

    # Combine all sheets
    df = pd.concat(
        [pd.read_excel(file_path, sheet_name=sheet)
         for sheet in excel.sheet_names],
        ignore_index=True
    )

    print("\nDataset Shape:", df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

else:
    print("Dataset not found! Check the file location.")
