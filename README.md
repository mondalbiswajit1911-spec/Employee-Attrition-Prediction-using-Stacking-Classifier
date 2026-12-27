# Employee Attrition Prediction using Stacking Classifier

End-to-end ML project predicting employee attrition using a stacking ensemble.

## Dataset
`HR_Employee_Attrition.csv` — IBM HR Analytics dataset, 1470 rows, 35 features.

## Pipeline
- EDA & feature analysis
- Preprocessing (imputation, scaling, one-hot encoding)
- Base models: LR, DT, RF, GB, SVC, KNN, NB
- StackingClassifier with 5-fold CV
- Evaluation: accuracy, F1, ROC-AUC, confusion matrix
- Cross-validation, feature importance
- Model saved as `stacking_attrition_model.pkl`

## Run
Open `Employee_Attrition_Stacking.ipynb` in Jupyter and run all cells.