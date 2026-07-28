import pandas as pd

# Sales data
sales = pd.DataFrame({
    "OrderID": [101, 102, 103, 104, 105],
    "Region": ["Dhaka", "Chattogram", "Dhaka", "Sylhet", "Chattogram"],
    "Product": ["Laptop", "Mouse", "Keyboard", "Monitor", "Laptop"],
    "Sales": [65000, 5000, 8000, 18000, 70000]
})

# Summary data
summary = sales.groupby("Region")["Sales"].sum().reset_index()

# Excel file বানানো with multiple sheets
with pd.ExcelWriter("report.xlsx") as writer:
    sales.to_excel(writer, sheet_name="Sales", index=False)
    summary.to_excel(writer, sheet_name="Summary", index=False)