import pandas as pd
import numpy as np

# Preprocessing
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

# Regression models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# Metrics
from sklearn.metrics import *

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/features.csv")

# -------------------------------
# CHECK CLASS DISTRIBUTION
# -------------------------------
def risk(x):
    if x <= 100:
        return 0
    elif x <= 1000:
        return 1
    else:
        return 2

df['risk'] = df['complaint_count'].apply(risk)

print("\nClass Distribution:")
print(df['risk'].value_counts())

# -------------------------------
# PREPROCESSING
# -------------------------------
df['state'] = LabelEncoder().fit_transform(df['state'])

X = df[['state', 'month', 'avg_sentiment']]
y_reg = df['complaint_count']
y_clf = df['risk']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Split
X_train, X_test, y_train_r, y_test_r = train_test_split(X_pca, y_reg, test_size=0.2, random_state=42)
_, _, y_train_c, y_test_c = train_test_split(X_pca, y_clf, test_size=0.2, random_state=42)

# -------------------------------
# REGRESSION MODELS
# -------------------------------
reg_models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor(),
    "GradientBoosting": GradientBoostingRegressor(),
    "AdaBoost": AdaBoostRegressor(),
    "ExtraTrees": ExtraTreesRegressor(),
    "KNN": KNeighborsRegressor(),
    "SVR": SVR()
}

print("\n===== REGRESSION MODEL RESULTS =====")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in reg_models.items():
    model.fit(X_train, y_train_r)
    pred = model.predict(X_test)

    mse = mean_squared_error(y_test_r, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_r, pred)
    r2 = r2_score(y_test_r, pred)

    cv = cross_val_score(model, X_pca, y_reg, cv=kf).mean()

    print(f"{name} | MAE:{mae:.2f} RMSE:{rmse:.2f} R2:{r2:.2f} CV:{cv:.2f}")

# -------------------------------
# CLASSIFICATION MODELS
# -------------------------------
clf_models = {
    "Logistic": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(),
    "RandomForest": RandomForestClassifier(),
    "GradientBoosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "ExtraTrees": ExtraTreesClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "NaiveBayes": GaussianNB()
}

print("\n===== CLASSIFICATION MODEL RESULTS =====")

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for name, model in clf_models.items():
    model.fit(X_train, y_train_c)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test_c, pred)
    precision = precision_score(y_test_c, pred, average='weighted', zero_division=0)
    recall = recall_score(y_test_c, pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test_c, pred, average='weighted', zero_division=0)

    cv = cross_val_score(model, X_pca, y_clf, cv=skf).mean()

    print(f"{name} | Acc:{acc:.2f} Prec:{precision:.2f} Recall:{recall:.2f} F1:{f1:.2f} CV:{cv:.2f}")