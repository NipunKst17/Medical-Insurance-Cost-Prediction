import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.feature_selection import SelectKBest, f_regression

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("insurance.csv")
df.head()

# Features and target
X = df.drop("charges", axis=1)
y = df["charges"]

# Identifying categorical and numerical columns
categorical_cols = ["sex", "smoker", "region"]
numerical_cols = ["age", "bmi", "children"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(drop="first"), categorical_cols)
    ]
)

# Feature selection
feature_selection = SelectKBest(score_func=f_regression, k=6)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Linear Regression
lr_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("feature_selection", feature_selection),
    ("model", LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
lr_pred = lr_pipeline.predict(X_test)

#Ridge Regression
ridge_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("feature_selection", feature_selection),
    ("model", Ridge(alpha=1.0))
])
ridge_pipeline.fit(X_train, y_train)
ridge_pred = ridge_pipeline.predict(X_test)

#Lasso Regression
lasso_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("feature_selection", feature_selection),
    ("model", Lasso(alpha=0.1))
])

lasso_pipeline.fit(X_train, y_train)
lasso_pred = lasso_pipeline.predict(X_test)

def evaluate(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name}")
    print("MSE:", mse)
    print("R2 Score:", r2)

evaluate("Linear Regression", y_test, lr_pred)
evaluate("Ridge Regression", y_test, ridge_pred)
evaluate("Lasso Regression", y_test, lasso_pred)

plt.scatter(y_test, ridge_pred)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Insurance Charges")
plt.show()

sorted_idx = y_test.argsort()

plt.plot(y_test.values[sorted_idx], label="Actual")
plt.plot(ridge_pred[sorted_idx], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted Charges")
plt.show()
