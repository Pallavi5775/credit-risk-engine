import pandas as pd

excel_path = "Modeling credit risl.xlsx"

# Load the Excel file
excel = pd.ExcelFile(excel_path)

print("Sheets found:")
for sheet in excel.sheet_names:
    print(f"- {sheet}")
    df = pd.read_excel(excel, sheet_name=sheet)
    print(f"  Columns: {list(df.columns)}")
    print(f"  Sample rows:\n{df.head(2)}\n")

print("\nIf you want to see links between sheets, look for columns with similar names or IDs.")
