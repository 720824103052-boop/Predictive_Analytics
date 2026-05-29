import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Load dataset
df = pd.read_csv("sales_data.csv")

print("Dataset")
print(df)

# Features and target
X = df[["Month"]]
y = df["Sales"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
error = mean_absolute_error(y_test, predictions)

print("\nMean Absolute Error:", error)

# Future prediction
future_months = pd.DataFrame({
    "Month": [13, 14, 15, 16]
})

future_sales = model.predict(future_months)

print("\nFuture Sales Predictions")

for month, sale in zip(future_months["Month"], future_sales):
    print(f"Month {month}: {sale:.2f}")

# Plot actual data
plt.figure(figsize=(8,6))

plt.scatter(X, y, label="Actual Sales")

# Regression line
plt.plot(X, model.predict(X), label="Prediction Line")

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Predictive Analytics Forecast")

plt.legend()

plt.show()