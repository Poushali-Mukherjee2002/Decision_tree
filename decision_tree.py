"""
Task 5: Decision Trees and Random Forests
Elevate Labs AI & ML Internship


"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text, plot_tree

# -----------------------------------------------------------------------------
# 1. Load Dataset & Prepare Features / Target
# -----------------------------------------------------------------------------
data_path = Path("heart.csv")
if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset '{data_path}' not found in current directory. "
        "Place 'heart.csv' alongside this script before running."
    )

df = pd.read_csv(data_path)
print(f"Loaded dataset with shape: {df.shape}")

# Target column name (update if your dataset uses a different target column)
target_col = "target"
if target_col not in df.columns:
    raise ValueError(
        f"Expected target column '{target_col}', but found columns: {list(df.columns)}"
    )

# Drop rows with missing values so splits are clean and unambiguous
missing_before = df.isnull().sum().sum()
if missing_before > 0:
    print(f"Dropping rows containing {missing_before} missing value entries...")
    df = df.dropna().copy()

# Encode any categorical columns into indicator (dummy) columns
X_raw = df.drop(columns=[target_col])
y = df[target_col]
X = pd.get_dummies(X_raw, drop_first=True)
feature_names = list(X.columns)

# Stratified split keeps class proportions balanced across train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)
print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}\n")

# -----------------------------------------------------------------------------
# 2. Train a Decision Tree Classifier & Visualize the Tree
# -----------------------------------------------------------------------------
# Unconstrained tree (max_depth=None) to observe full growth and overfitting
dt_full = DecisionTreeClassifier(criterion="gini", random_state=42)
dt_full.fit(X_train, y_train)

dt_train_acc = dt_full.score(X_train, y_train)
dt_test_acc = dt_full.score(X_test, y_test)
print("=== Full Decision Tree (max_depth=None) ===")
print(f"Train Accuracy  : {dt_train_acc:.4f}")
print(f"Test Accuracy   : {dt_test_acc:.4f}")
print(f"Tree Depth      : {dt_full.get_depth()}")
print(f"Number of Leaves: {dt_full.get_n_leaves()}\n")

# Print readable decision rules for the top levels
tree_rules = export_text(dt_full, feature_names=feature_names, max_depth=3)
print("Decision Tree Rules (Top 3 Levels):")
print(tree_rules)

# Save a Matplotlib plot of the tree (capped at depth 3 for readability)
class_labels = [str(cls) for cls in sorted(y.unique())]
plt.figure(figsize=(18, 8))
plot_tree(
    dt_full,
    feature_names=feature_names,
    class_names=class_labels,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9,
)
plt.title("Decision Tree Classifier (Top 3 Levels)")
plt.tight_layout()
plt.savefig("decision_tree_plot.png", dpi=300)
plt.close()

# Export DOT file for Graphviz rendering:
# Terminal command: dot -Tpng decision_tree.dot -o decision_tree_graphviz.png
export_graphviz(
    dt_full,
    out_file="decision_tree.dot",
    feature_names=feature_names,
    class_names=class_labels,
    filled=True,
    rounded=True,
    special_characters=True,
)
print("Saved 'decision_tree_plot.png' and 'decision_tree.dot'.\n")

# -----------------------------------------------------------------------------
# 3. Analyze Overfitting & Control Tree Depth
# -----------------------------------------------------------------------------
depth_candidates = [1, 2, 3, 4, 5, 6, 8, 10, None]
train_scores = []
test_scores = []

print("=== Overfitting Analysis Across max_depth ===")
for depth in depth_candidates:
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42,
    )
    model.fit(X_train, y_train)
    tr_score = model.score(X_train, y_train)
    te_score = model.score(X_test, y_test)
    train_scores.append(tr_score)
    test_scores.append(te_score)
    print(f"max_depth={str(depth):>4} -> Train Acc: {tr_score:.4f} | Test Acc: {te_score:.4f}")

# Plot train vs. test accuracy across tree depths
x_labels = [str(d) for d in depth_candidates]
plt.figure(figsize=(9, 5))
plt.plot(x_labels, train_scores, marker="o", label="Train Accuracy")
plt.plot(x_labels, test_scores, marker="s", label="Test Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Depth vs. Accuracy (Overfitting Analysis)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("tree_depth_overfitting.png", dpi=300)
plt.close()
print("Saved 'tree_depth_overfitting.png'.\n")

# Controlled-depth tree for side-by-side comparison
dt_controlled = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
dt_controlled.fit(X_train, y_train)

# -----------------------------------------------------------------------------
# 4. Train a Random Forest & Compare Accuracy
# -----------------------------------------------------------------------------
rf_model = RandomForestClassifier(
    n_estimators=200,
    criterion="gini",
    max_depth=None,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)

dt_full_preds = dt_full.predict(X_test)
dt_ctrl_preds = dt_controlled.predict(X_test)
rf_preds = rf_model.predict(X_test)

print("=== Model Comparison on Held-Out Test Set ===")
print(f"Full Decision Tree (max_depth=None) Accuracy : {accuracy_score(y_test, dt_full_preds):.4f}")
print(f"Controlled Decision Tree (max_depth=4) Acc.  : {accuracy_score(y_test, dt_ctrl_preds):.4f}")
print(f"Random Forest (n_estimators=200) Accuracy    : {accuracy_score(y_test, rf_preds):.4f}\n")

print("Random Forest Classification Report:")
print(classification_report(y_test, rf_preds, target_names=class_labels))
print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_preds))
print()

# -----------------------------------------------------------------------------
# 5. Interpret Feature Importances
# -----------------------------------------------------------------------------
importances = pd.Series(
    rf_model.feature_importances_, index=feature_names
).sort_values(ascending=False)

print("=== Top 10 Features by Random Forest Impurity Importance ===")
print(importances.head(10).to_string())
print()

top_n = min(10, len(importances))
plt.figure(figsize=(9, 5))
importances.head(top_n).iloc[::-1].plot(kind="barh")
plt.xlabel("Mean Decrease in Impurity")
plt.ylabel("Feature")
plt.title(f"Top {top_n} Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=300)
plt.close()
print("Saved 'feature_importances.png'.\n")

# -----------------------------------------------------------------------------
# 6. Evaluate Using Stratified Cross-Validation
# -----------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

dt_ctrl_cv = cross_val_score(dt_controlled, X, y, cv=cv, scoring="accuracy")
rf_cv = cross_val_score(rf_model, X, y, cv=cv, scoring="accuracy")

print("=== 5-Fold Stratified Cross-Validation Accuracy ===")
print(
    f"Controlled Decision Tree (max_depth=4) : "
    f"{dt_ctrl_cv.mean():.4f} +/- {dt_ctrl_cv.std():.4f}"
)
print(
    f"Random Forest (n_estimators=200)       : "
    f"{rf_cv.mean():.4f} +/- {rf_cv.std():.4f}"
)
