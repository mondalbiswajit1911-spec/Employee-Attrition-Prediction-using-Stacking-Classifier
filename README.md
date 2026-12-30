# Employee Attrition Prediction using Stacking Classifier

End-to-end ML project predicting employee attrition on the IBM HR Analytics dataset.

## Dataset
`HR_Employee_Attrition.csv` — 1470 rows, 35 features. Target: `Attrition` (Yes/No). Class imbalance: 1233 No / 237 Yes.

## Results
- Stacking (RF, GB, SVC, LR → LR meta) test accuracy **0.878**, F1 **0.471**, ROC-AUC **0.817**.
- 5-fold CV ROC-AUC: **0.836 ± 0.023**.
- Best single base model by AUC: SVC (0.805).

## Pipeline (in notebook)
EDA → drop constant cols (EmployeeCount, Over18, StandardHours) → preprocessing (impute/scale/one-hot) → train/test split (80/20, stratified) → base models → StackingClassifier → evaluation, CV , feature importance.

## Run
Open `Employee_Attrition_Stacking.ipynb` in Jupyter and run all cells.