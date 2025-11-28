import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Generate synthetic sales data
np.random.seed(0)
n_samples = 100
dates = pd.date_range(start='2023-01-01', periods=n_samples)
product_id = np.random.choice(['A', 'B', 'C'], size=n_samples)
sales = np.random.randint(10, 100, size=n_samples)
price = np.random.uniform(5, 20, size=n_samples)
advertising_spend = np.random.randint(0, 50, size=n_samples)

df = pd.DataFrame({
    'date': dates,
    'product_id': product_id,
    'sales': sales,
    'price': price,
    'advertising_spend': advertising_spend
})

# Feature Engineering (example: time-based features)
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek

# One-hot encode categorical variables (product_id)
df = pd.get_dummies(df, columns=['product_id'])

# Select features and target variable
features = ['price', 'advertising_spend', 'month', 'day_of_week', 'product_id_A', 'product_id_B', 'product_id_C']
target = 'sales'

X = df[features]
y = df[target]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Plotting predictions vs actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2) # Diagonal line for reference
plt.show()

# Example: Predict sales for the next month (using a simplified approach)
# Create a dataframe for the next month with some sample values
future_dates = pd.date_range(start='2023-11-01', periods=30)
future_df = pd.DataFrame({
    'date': future_dates,
    'price': np.full(30, df['price'].mean()), # Use mean price
    'advertising_spend': np.full(30, df['advertising_spend'].mean()), # Use mean advertising spend
})

future_df['month'] = future_df['date'].dt.month
future_df['day_of_week'] = future_df['date'].dt.dayofweek

# Assuming product mix remains similar, use the average proportions from the original data
product_a_proportion = df['product_id_A'].mean()
product_b_proportion = df['product_id_B'].mean()
product_c_proportion = df['product_id_C'].mean()

future_df['product_id_A'] = np.full(30, product_a_proportion)
future_df['product_id_B'] = np.full(30, product_b_proportion)
future_df['product_id_C'] = np.full(30, product_c_proportion)

future_X = future_df[['price', 'advertising_spend', 'month', 'day_of_week', 'product_id_A', 'product_id_B', 'product_id_C']]
future_predictions = model.predict(future_X)

print("Predicted Sales for Next Month:")
print(future_predictions)