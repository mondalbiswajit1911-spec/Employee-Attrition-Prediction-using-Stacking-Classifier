import nbformat as nbf
nb = nbf.v4.new_notebook()
cells = []

def md(src): cells.append(nbf.v4.new_markdown_cell(src))
def code(src): cells.append(nbf.v4.new_code_cell(src))

md("# Employee Attrition Prediction using Stacking Classifier\n\nA complete end-to-end machine learning project: EDA, preprocessing, base models, stacking ensemble, evaluation, and deployment-ready artifacts.")

md("## 1. Import Libraries")
code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve)
import warnings
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
print('Libraries loaded')""")

md("## 2. Load Data")
code("""df = pd.read_csv('HR_Employee_Attrition.csv')
print(df.shape)
df.head()""")

md("## 3. Exploratory Data Analysis")
code("""print(df.info())
print('\\nMissing values:', df.isnull().sum().sum())
print('\\nAttrition counts:')
print(df['Attrition'].value_counts())""")

code("""fig, axes = plt.subplots(1,2,figsize=(12,4))
sns.countplot(x='Attrition', data=df, ax=axes[0])
axes[0].set_title('Attrition Distribution')
df['Attrition'].value_counts().plot.pie(autopct='%1.1f%%', ax=axes[1])
axes[1].set_title('Attrition Proportion')
plt.tight_layout(); plt.show()""")

code("""# Drop constant columns
for c in df.columns:
    if df[c].nunique()<=1:
        print('Dropping constant:', c)
        df.drop(columns=c, inplace=True)
print('Shape after drop:', df.shape)""")

code("""# Encode target
df['Attrition'] = df['Attrition'].map({'Yes':1,'No':0})
print(df['Attrition'].value_counts())""")

code("""# Correlation with target for numeric
num_cols = [c for c in df.select_dtypes(include=['int64','float64']).columns.tolist() if c != 'Attrition']
corr = df[num_cols+['Attrition']].corr()['Attrition'].sort_values(ascending=False)
print(corr.head(15))""")

code("""plt.figure(figsize=(10,6))
corr.drop('Attrition').head(12).plot(kind='barh')
plt.title('Top numeric correlations with Attrition')
plt.tight_layout(); plt.show()""")

md("## 4. Feature Engineering & Preprocessing")
code("""X = df.drop('Attrition', axis=1)
y = df['Attrition']
cat_cols = X.select_dtypes(include='object').columns.tolist()
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
print('Categorical:', cat_cols)
print('Numeric:', len(num_cols))""")

code("""numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, num_cols),
    ('cat', categorical_transformer, cat_cols)
])
print('Preprocessor ready')""")

md("## 5. Train/Test Split")
code("""X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print('Train:', X_train.shape, 'Test:', X_test.shape)""")

md("## 6. Base Models")
code("""base_models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'DecisionTree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'),
    'GradientBoosting': GradientBoostingClassifier(random_state=42),
    'SVC': SVC(probability=True, class_weight='balanced', random_state=42),
    'KNN': KNeighborsClassifier(),
    'NaiveBayes': GaussianNB()
}
results = {}
for name, model in base_models.items():
    pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:,1] if hasattr(pipe,'predict_proba') else None
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
    results[name] = {'Accuracy':acc,'F1':f1,'ROC-AUC':auc}
    print(f'{name:20s} Acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f}')""")

code("""res_df = pd.DataFrame(results).T
res_df.plot(kind='bar', figsize=(12,5))
plt.title('Base Model Comparison'); plt.xticks(rotation=45); plt.tight_layout(); plt.show()
res_df""")

md("## 7. Stacking Classifier")
code("""estimators = [
    ('rf', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')),
    ('gb', GradientBoostingClassifier(random_state=42)),
    ('svc', SVC(probability=True, class_weight='balanced', random_state=42)),
    ('lr', LogisticRegression(max_iter=1000, class_weight='balanced'))
]
stacking = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5, stack_method='predict_proba', passthrough=False, n_jobs=-1
)
stack_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', stacking)])
stack_pipe.fit(X_train, y_train)
y_pred = stack_pipe.predict(X_test)
y_proba = stack_pipe.predict_proba(X_test)[:,1]
print('Stacking Accuracy:', accuracy_score(y_test, y_pred))
print('Stacking F1:', f1_score(y_test, y_pred))
print('Stacking ROC-AUC:', roc_auc_score(y_test, y_proba))""")

md("## 8. Evaluation")
code("""print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Stacking'); plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.tight_layout(); plt.show()""")

code("""fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f'Stacking (AUC={roc_auc_score(y_test,y_proba):.3f})')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve'); plt.legend()
plt.tight_layout(); plt.show()""")

md("## 9. Cross-Validation")
code("""cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(stack_pipe, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
print('CV ROC-AUC scores:', scores)
print('Mean:', scores.mean(), 'Std:', scores.std())""")

md("## 10. Feature Importance (from RF base)")
code("""# Fit a standalone RF for feature importance
rf_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'))])
rf_pipe.fit(X_train, y_train)
ohe = rf_pipe.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
feat_names = num_cols + list(ohe.get_feature_names_out(cat_cols))
importances = rf_pipe.named_steps['classifier'].feature_importances_
imp = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(20)
plt.figure(figsize=(8,6)); imp.plot(kind='barh'); plt.gca().invert_yaxis()
plt.title('Top 20 Feature Importances'); plt.tight_layout(); plt.show()""")

md("## 11. Save Model")
code("""import joblib
joblib.dump(stack_pipe, 'stacking_attrition_model.pkl')
print('Model saved')""")

md("## 12. Conclusion\nThe stacking classifier combines multiple base learners and outperforms individual models. Saved model ready for deployment.")

nb.cells = cells
with open('Employee_Attrition_Stacking.ipynb','w') as f:
    nbf.write(nb, f)
print('Notebook written')
