import sys

# ==========================================
# 2. IMPORT LIBRARIES
# ==========================================
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.model_selection import train_test_split
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.linear_model import LinearRegression
    from sklearn import metrics
    import os
except ImportError as e:
    print(f"\nERROR: {e}")
    print("REPAIR STEPS:")
    print("1. Run: python -m ensurepip --default-pip")
    print("2. Run: python -m pip install pandas numpy matplotlib seaborn scikit-learn")
    sys.exit(1)

# ==========================================
# 3. DATA LOADING (Local or Google Drive)
# ==========================================
# Configuration: Set your filename here
file_name = '50_Startups.csv' 

def load_data(filename):
    # Check if running in Google Colab
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        # Path based on the folder ID you provided previously
        path = f'/content/drive/MyDrive/AI Projects/{filename}'
        if os.path.exists(path):
            return pd.read_csv(path)
    except ImportError:
        # If running LOCALLY (like on your Desktop)
        if os.path.exists(filename):
            print(f"Loading local file: {filename}")
            return pd.read_csv(filename)
        else:
            print(f"Warning: '{filename}' not found locally. Searching for file...")
            
    # Fallback: Synthetic data generation for demonstration
    print("Generating synthetic data for demonstration...")
    data = {
        'R&D Spend': np.random.uniform(50000, 165000, 50),
        'Administration': np.random.uniform(50000, 185000, 50),
        'Marketing Spend': np.random.uniform(0, 475000, 50),
        'State': np.random.choice(['New York', 'California', 'Florida'], 50)
    }
    df = pd.DataFrame(data)
    df['Profit'] = (df['R&D Spend'] * 0.8) + (df['Marketing Spend'] * 0.05) + \
                   (df['Administration'] * 0.02) + np.random.normal(40000, 5000, 50)
    return df

df = load_data(file_name)

# ==========================================
# 4. EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
print("\n--- Dataset Overview ---")
print(df.head())
print("\n--- Summary Statistics ---")
print(df.describe())

# Check correlations
plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='Blues')
plt.title('Feature Correlation Matrix')
plt.show()

# ==========================================
# 5. PREPROCESSING
# ==========================================
# Separate Features (X) and Target (y)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# One-Hot Encoding for 'State' column
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(drop='first'), ['State'])], remainder='passthrough')
X = np.array(ct.fit_transform(X))

# ==========================================
# 6. TRAINING THE MODEL
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

regressor = LinearRegression()
regressor.fit(X_train, y_train)

# ==========================================
# 7. EVALUATION
# ==========================================
y_pred = regressor.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"R² Score: {metrics.r2_score(y_test, y_pred):.4f}")
print(f"MAE:  ${metrics.mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE: ${np.sqrt(metrics.mean_squared_error(y_test, y_pred)):.2f}")

# ==========================================
# 8. FEATURE IMPORTANCE & INSIGHTS
# ==========================================
feature_names = ['State_Florida', 'State_New York', 'R&D Spend', 'Administration', 'Marketing Spend']
coefficients = pd.DataFrame(regressor.coef_, index=feature_names, columns=['Impact on Profit ($)'])
print("\n--- Investment Insights ---")
print(coefficients.sort_values(by='Impact on Profit ($)', ascending=False))

# ==========================================
# 9. PERFORMANCE VISUALIZATION
# ==========================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Actual Profit ($)')
plt.ylabel('Predicted Profit ($)')
plt.title('Actual vs. Predicted Profit')
plt.grid(True)
plt.show()
