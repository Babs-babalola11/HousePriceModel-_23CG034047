# model_development.py

# ========================
# 1. Import Required Libraries
# ========================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# ========================
# 2. Load the Dataset
# ========================
# Replace 'house_prices.csv' with your dataset file
data = pd.read_csv("model/house_prices.csv")

# Preview data
print("First 5 rows of dataset:\n", data.head())
print("\nDataset info:\n", data.info())

# ========================
# 3. Handle Missing Values
# ========================
# Fill numerical missing values with median
num_cols = data.select_dtypes(include=np.number).columns.tolist()
data[num_cols] = data[num_cols].fillna(data[num_cols].median())

# Fill categorical missing values with mode
cat_cols = data.select_dtypes(include='object').columns.tolist()
data[cat_cols] = data[cat_cols].fillna(data[cat_cols].mode().iloc[0])

# ========================
# 4. Feature Selection
# ========================
# Example: Drop columns not needed (like ID columns)
if 'Id' in data.columns:
    data = data.drop('Id', axis=1)

# Separate features and target
X = data.drop("SalePrice", axis=1)  # Replace 'SalePrice' with your target column
y = data["SalePrice"]

# ========================
# 5. Encoding & Scaling
# ========================
# Identify categorical and numerical columns
num_features = X.select_dtypes(include=np.number).columns.tolist()
cat_features = X.select_dtypes(include='object').columns.tolist()

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
    ])

# ========================
# 6. Train-Test Split
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ========================
# 7. Model Pipeline
# ========================
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# ========================
# 8. Train the Model
# ========================
model_pipeline.fit(X_train, y_train)
print("\nModel training completed.")

# ========================
# 9. Evaluate the Model
# ========================
y_pred = model_pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.2f}")

# ========================
# 10. Save the Trained Model
# ========================
with open("model/house_price_model.pkl", "wb") as f:
    pickle.dump(model_pipeline, f)

print("\nModel saved successfully as 'house_price_model.pkl'.")
