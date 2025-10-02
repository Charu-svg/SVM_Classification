# SVM_tutorial.py  (or run in a Jupyter notebook cell)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score

# 1. Load dataset
data = load_breast_cancer()
X = data.data        # shape (n_samples, n_features)
y = data.target      # binary: 0 or 1
print("Features shape:", X.shape)
print("Classes:", np.unique(y), "Names:", data.target_names)

# 2. Train / test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Baseline: Pipeline with scaling + linear SVM
pipe_linear = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="linear", C=1.0))   # SVC with linear kernel (also could use LinearSVC)
])

pipe_linear.fit(X_train, y_train)
y_pred_lin = pipe_linear.predict(X_test)
print("\nLinear SVM test accuracy:", accuracy_score(y_test, y_pred_lin))
print(classification_report(y_test, y_pred_lin))

# 4. RBF kernel SVM baseline
pipe_rbf = Pipeline([
    ("scaler", StandardScaler()),
    ("svc", SVC(kernel="rbf", C=1.0, gamma="scale"))
])
pipe_rbf.fit(X_train, y_train)
y_pred_rbf = pipe_rbf.predict(X_test)
print("\nRBF SVM test accuracy:", accuracy_score(y_test, y_pred_rbf))
print(classification_report(y_test, y_pred_rbf))

# 5. Cross-validation scores (quick)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores_lin = cross_val_score(pipe_linear, X, y, cv=cv, scoring="accuracy")
scores_rbf = cross_val_score(pipe_rbf, X, y, cv=cv, scoring="accuracy")
print("\nCV accuracy (linear):", np.round(scores_lin, 4), "mean:", scores_lin.mean())
print("CV accuracy (rbf):", np.round(scores_rbf, 4), "mean:", scores_rbf.mean())

# 6. Hyperparameter tuning with GridSearchCV (search C and gamma)
param_grid = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10, 100]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100],
     "svc__gamma": ["scale", "auto", 0.01, 0.001, 0.0001]}
]
pipe = Pipeline([("scaler", StandardScaler()), ("svc", SVC())])
grid = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
print("\nBest params from grid search:", grid.best_params_)
print("Best CV score:", grid.best_score_)

best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)
print("\nTest accuracy (best model):", accuracy_score(y_test, y_pred_best))
print(classification_report(y_test, y_pred_best))

# 7. Visualize decision boundaries in 2D 
# (we will train separate SVMs on PCA(2) data for plotting)

# Note: This is for visualization only. 
# The model used for real predictions above uses all features.

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2, random_state=0)
X_pca = pca.fit_transform(X_scaled)

# Split PCA data for plotting
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42, stratify=y)

# Train SVMs on 2D PCA data
svc_lin_2d = SVC(kernel="linear", C=1.0).fit(X2_train, y2_train)
svc_rbf_2d = SVC(kernel="rbf", C=1.0, gamma="scale").fit(X2_train, y2_train)

def plot_decision_boundary(clf, X, y, title="", ax=None):
    if ax is None:
        ax = plt.gca()
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                         np.linspace(y_min, y_max, 400))
    mesh = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.predict(mesh)
    Z = Z.reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.2)
    ax.scatter(X[:,0], X[:,1], c=y, s=30, edgecolor='k', cmap=plt.cm.Set1)
    ax.set_title(title)

# Plot linear vs RBF decision boundaries
fig, axes = plt.subplots(1, 2, figsize=(12,5))
plot_decision_boundary(svc_lin_2d, X_pca, y, title="Linear SVM on PCA(2)", ax=axes[0])
plot_decision_boundary(svc_rbf_2d, X_pca, y, title="RBF SVM on PCA(2)", ax=axes[1])
plt.show()
from sklearn.metrics import classification_report, confusion_matrix

print("Linear SVM (PCA 2D) Classification Report:")
print(classification_report(y2_test, svc_lin_2d.predict(X2_test)))

print("RBF SVM (PCA 2D) Classification Report:")
print(classification_report(y2_test, svc_rbf_2d.predict(X2_test)))
