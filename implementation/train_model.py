import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

# ======================================
# LOAD DATASET
# ======================================

df = pd.read_csv(
    "../data/diabetes.csv"
)

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    "target",
    axis=1
)

y = df["target"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# FEATURE SCALING
# ======================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# MODEL
# ======================================

model = KNeighborsRegressor(
    n_neighbors=5
)

# ======================================
# TRAIN MODEL
# ======================================

model.fit(
    X_train,
    y_train
)

# ======================================
# SAVE MODEL
# ======================================

joblib.dump(
    model,
    "../models/knn_regressor.pkl"
)

joblib.dump(
    scaler,
    "../models/scaler.pkl"
)

print("✅ Model Saved Successfully")