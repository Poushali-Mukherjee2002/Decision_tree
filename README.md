# Task 5: Decision Trees and Random Forests

This repository contains the solution for **Task 5: Decision Trees and Random Forests** as part of the **Elevate Labs AI & ML Internship**. The project implements classification models using `scikit-learn` on the Heart Disease dataset (1,025 rows, 14 columns), analyzes overfitting across tree depths, compares Decision Trees against a Random Forest ensemble, interprets feature importances, and evaluates performance using 5-fold stratified cross-validation.

## Repository Contents

- `decision_tree.py` — Complete Python script covering preprocessing, model training, visualization, evaluation, and cross-validation.
- `heart.csv` — Dataset used for training and evaluation (1,025 samples, 820 train / 205 test split).
- `decision_tree_plot.png` — Matplotlib visualization of the Decision Tree (top 3 levels).
- `decision_tree.dot` — Exported Graphviz DOT file of the full Decision Tree.
- `tree_depth_overfitting.png` — Plot comparing train vs. test accuracy across different `max_depth` values.
- `feature_importances.png` — Bar chart of the top 10 most important features from the Random Forest model.

## Tools & Libraries Used

- Python
- `pandas`
- `matplotlib`
- `scikit-learn`
- Graphviz (optional, for rendering `decision_tree.dot`)

## How to Run

1. Ensure `heart.csv` is in the same directory as `decision_tree.py`.
2. Install dependencies if needed:
   ```bash
   pip install pandas matplotlib scikit-learn
   ```
3. Run the script:
   ```bash
   python decision_tree.py
   ```
4. *(Optional)* If Graphviz is installed, render the `.dot` file to a PNG:
   ```bash
   dot -Tpng decision_tree.dot -o decision_tree_graphviz.png
   ```

## Workflow Summary

1. **Data Preparation:** Loaded the dataset (`1025 x 14`), encoded categorical columns if any, and split into `820` training samples and `205` test samples using an 80/20 stratified split (`random_state=42`).
2. **Decision Tree & Visualization:** Trained an unconstrained `DecisionTreeClassifier` (`criterion="gini"`, resulting depth `9`, `49` leaves), printed the top 3 levels of decision rules, saved `decision_tree_plot.png`, and exported `decision_tree.dot`.
3. **Overfitting Analysis:** Evaluated `max_depth` across `[1, 2, 3, 4, 5, 6, 8, 10, None]` and saved `tree_depth_overfitting.png`.
4. **Random Forest Comparison:** Trained a `RandomForestClassifier` (`n_estimators=200`) and compared test accuracy, classification report, and confusion matrix against the Decision Tree models.
5. **Feature Importance:** Extracted mean decrease in impurity (`feature_importances_`) from the Random Forest and saved `feature_importances.png`.
6. **Cross-Validation:** Evaluated both the controlled Decision Tree (`max_depth=4`) and the Random Forest (`n_estimators=200`) using 5-fold `StratifiedKFold` cross-validation.

## Results

| Model | Test Accuracy | 5-Fold CV Accuracy |
| :--- | :---: | :---: |
| Full Decision Tree (`max_depth=None`, depth 9) | `98.54%` (`1.0000` train) | — |
| Controlled Decision Tree (`max_depth=4`) | `83.90%` (`0.8854` train) | `84.98% ± 2.46%` |
| Random Forest (`n_estimators=200`) | `100.00%` | `99.61% ± 0.78%` |

### Top 10 Features (Random Forest Impurity Importance)

| Rank | Feature | Importance |
| :---: | :--- | :---: |
| 1 | `cp` | `0.1448` |
| 2 | `thalach` | `0.1181` |
| 3 | `ca` | `0.1110` |
| 4 | `oldpeak` | `0.1056` |
| 5 | `thal` | `0.1018` |
| 6 | `age` | `0.0918` |
| 7 | `chol` | `0.0766` |
| 8 | `exang` | `0.0742` |
| 9 | `trestbps` | `0.0712` |
| 10 | `slope` | `0.0452` |

### Key Visualizations

#### Decision Tree (Top 3 Levels)
![Decision Tree Plot](decision_tree_plot.png)

#### Overfitting Analysis: Tree Depth vs. Accuracy
![Tree Depth Overfitting](tree_depth_overfitting.png)

#### Top 10 Feature Importances (Random Forest)
![Feature Importances](feature_importances.png)

## Key Takeaways

- Shallow trees (`max_depth=1` and `2` at `72.20%` test accuracy) underfit the data, whereas deeper trees capture finer splits up to `98.54%` test accuracy at `max_depth=10` and `None`.
- Restricting `max_depth=4` gives a simpler, more constrained single tree (`83.90%` test accuracy, `84.98% ± 2.46%` 5-fold CV accuracy), while the Random Forest ensemble reaches `100.00%` test accuracy and `99.61% ± 0.78%` 5-fold CV accuracy across all 205 test samples (`100` class `0` and `105` class `1` correctly classified).
- Because this 1,025-row dataset contains duplicated patient records, some identical or near-identical profiles appear across splits, contributing to the very high tree and forest scores.
