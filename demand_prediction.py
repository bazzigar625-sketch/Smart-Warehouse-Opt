import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from knapsack_optimizer import knapsack

# Read CSV
data = pd.read_csv("sales_data.csv")

# Store Random Forest predictions for Knapsack
predicted_demands = []

print("\n===== DEMAND FORECASTING =====\n")

for index, row in data.iterrows():

    # 12 months sales history
    sales = [
        row["M1"], row["M2"], row["M3"], row["M4"],
        row["M5"], row["M6"], row["M7"], row["M8"],
        row["M9"], row["M10"], row["M11"], row["M12"]
    ]

    # Months 1-12
    X = np.array(range(1, 13)).reshape(-1, 1)
    y = np.array(sales)

    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X, y)
    lr_prediction = round(lr_model.predict([[13]])[0])

    # Random Forest
    rf_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X, y)
    rf_prediction = round(rf_model.predict([[13]])[0])

    # Store RF prediction for Knapsack
    predicted_demands.append(rf_prediction)

    print(f"{row['Product']}")
    print(f"  Linear Regression Prediction : {lr_prediction}")
    print(f"  Random Forest Prediction     : {rf_prediction}")
    print()

# ---------------------------------------
# Generate Knapsack Values
# ---------------------------------------

print("\n===== PRODUCT VALUES =====\n")

values = []
weights = []

for i, row in data.iterrows():

    value = predicted_demands[i] * row["ProfitPerUnit"]

    values.append(value)
    weights.append(row["Weight"])

    print(
        f"{row['Product']} -> "
        f"Demand: {predicted_demands[i]}, "
        f"Value: {value}"
    )

# ---------------------------------------
# Knapsack Optimization
# ---------------------------------------

capacity = 40

n = len(values)

dp = knapsack(capacity, weights, values, n)

print("\n===== OPTIMIZATION RESULT =====")
print("\nMaximum Profit:", dp[n][capacity])

# Find selected products
selected_products = []

w = capacity

for i in range(n, 0, -1):

    if dp[i][w] != dp[i - 1][w]:

        selected_products.append(data.iloc[i - 1]["Product"])

        w -= weights[i - 1]

print("\nSelected Products:")

for product in reversed(selected_products):
    print(product)

# ---------------------------------------
# Weight Utilization
# ---------------------------------------

total_weight = 0

for product in selected_products:

    idx = data[data["Product"] == product].index[0]

    total_weight += weights[idx]

print("\nTotal Weight Used:", total_weight)
print("Warehouse Capacity:", capacity)

# ---------------------------------------
# Results Table
# ---------------------------------------

results = pd.DataFrame({
    "Product": data["Product"],
    "Predicted Demand": predicted_demands,
    "Weight": weights,
    "Value": values
})

print("\n===== RESULTS SUMMARY =====\n")
print(results.to_string(index=False))

# Save Results
results.to_csv("results_summary.csv", index=False)

print("\nResults saved to results_summary.csv")