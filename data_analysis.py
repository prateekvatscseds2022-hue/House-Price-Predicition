import pandas as pd
import numpy as np                      # NEW: needed for RMSE (square root)
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import os 
path=kagglehub.dataset_download("camnugent/california-housing-prices")

print("Dataaset path:", path)

csv_files=[file for file in os.listdir(path) if file.endswith(".csv")]
print("CSV files in dataset folder:", csv_files)
csv_path=os.path.join(path,csv_files[0])
df=pd.read_csv(csv_path)

print("\nFirst 5 rows")
print(df.head())
# Display first 5 rows
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("Missing Values:")
print(df.isnull().sum())

# FIXED: assign the result back instead of using inplace=True
df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

# Seprate features and target variable
X=df.drop('median_house_value',axis=1)
y=df['median_house_value']
X=pd.get_dummies(X,columns=['ocean_proximity'],dtype=int)

# Data Types
print("\nData Types:")
print(df.dtypes)


# Statistical Summary
print("\nStatistical Summary:")     
print(df.describe())

# Duplicate Values
print("\nDuplicate Values:")
print(df.duplicated().sum())


# Check missing values before handling
print("Before Handling:")
print(df.isnull().sum())


# Fill missing numerical values with median
# FIXED: removed "df['total_bedrooms'] = ... inplace=True" (that wiped the whole column to None)
df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].median())

# Check missing values after handling
print("\nAfter Handling:")
print(df.isnull().sum())

# Histogram


plt.figure(figsize=(10,6))
plt.hist(df['median_house_value'], bins=30, color='blue', edgecolor='black')
plt.title("House Price Prediction")
plt.xlabel("Median House Value")
plt.ylabel("Frequency")
plt.show()


# Scatter Plot
plt.figure(figsize=(10,6))

plt.scatter(df['total_rooms'], df['median_house_value'], alpha=0.5)

plt.title("House Price Prediction")
plt.xlabel("Total Rooms")
plt.ylabel("Median House Value")
plt.show()


# Correlation Heatmap
plt.figure(figsize=(10,6))
numeric_df=df.select_dtypes(include='number')
sns.heatmap(numeric_df.corr(),annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# Handle missing values
numeric_features=df.drop(columns=['median_house_value']).select_dtypes(include='number').columns
df[numeric_features]=df[numeric_features].fillna(df[numeric_features].median())
# FIXED: exclude='number' finds text columns on every pandas version
categorical_features=df.select_dtypes(exclude='number').columns

for col in categorical_features:
    if not df[col].mode().empty:
        df[col]=df[col].fillna(df[col].mode()[0])   

print("\nMissing Values After Handling:")
print(df.isnull().sum())




# MACHINE LEARNING MODEL

X=df.drop('median_house_value',axis=1)
y=df['median_house_value']
# Fill missing values for numerical features with median
numeric_features=X.select_dtypes(include=['number']).columns
for col in numeric_features:
    # FIXED: assign back instead of inplace=True
    X[col] = X[col].fillna(X[col].median())
# Fill missing values for categorical features with mode
# FIXED: assign back, and skip empty mode (this was the cause of KeyError: 0)
for col in X.select_dtypes(exclude='number').columns:
    if X[col].isnull().any() and not X[col].mode().empty:
        X[col] = X[col].fillna(X[col].mode()[0])

print("Missing Values After Handling:")
print(X.isnull().sum())
print("\nFeatures (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())

# Identify categorical and numerical features
categorical_features=X.select_dtypes(exclude='number').columns
print("\nCategorical Features:")
print(categorical_features)


# One Hot Encoding for categorical features
X=pd.get_dummies(X,columns=['ocean_proximity'],dtype=int)
print(X.head())


# Train-Test Split
# (the duplicate train_test_split that appeared above this line was removed)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("\nTraining Set Shape:", X_train.shape)
print("Testing Set Shape:", X_test.shape) 

# NEW: safety checks before training
print("\nMissing values in X_train:", X_train.isnull().sum().sum())
print("Missing values in y_train:", y_train.isnull().sum())
print("Missing values in X_test :", X_test.isnull().sum().sum())
print("Missing values in y_test :", y_test.isnull().sum())
print("Train/Test columns match:", list(X_train.columns) == list(X_test.columns))
assert X_train.isnull().sum().sum() == 0, "X_train still has NaN"
assert y_train.isnull().sum() == 0, "y_train still has NaN"
assert list(X_train.columns) == list(X_test.columns), "Train/Test columns differ"


# Train Model 
# Import Linear Regression model
from sklearn.linear_model import LinearRegression
# Create
model=LinearRegression()
# Train
model.fit(X_train,y_train)

print("Model training completed successfully!")


# MODEL EVALUATION (NEW)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"MAE  (Mean Absolute Error)    : {mae:,.2f}")
print(f"MSE  (Mean Squared Error)     : {mse:,.2f}")
print(f"RMSE (Root Mean Squared Error): {rmse:,.2f}")
print(f"R2 Score                      : {r2:.4f}")

import joblib

joblib.dump(model,'house_price_model.pkl')
print("Model saved Successfully")
