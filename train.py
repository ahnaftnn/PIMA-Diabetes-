import numpy as np
import pandas as pd


from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    cross_val_score, GridSearchCV
)
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.impute import SimpleImputer
import joblib

df= pd.read_csv("diabetes.csv")
print(f'Dataset shape: {df.shape}  →  {df.shape[0]} rows × {df.shape[1]} columns')
print(f'\nColumn names: {df.columns.tolist()}')
df.head()

zero_invalid_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

df_clean = df.copy()
for col in zero_invalid_cols:
    
    df_clean[col] = df_clean[col].replace(0, np.nan)
    
imputer = SimpleImputer(strategy='median')

df_clean[zero_invalid_cols] = imputer.fit_transform(df_clean[zero_invalid_cols])
print(f'Missing values after imputation: {df_clean.isnull().sum().sum()}')

feature_cols = [c for c in df_clean.columns if c != 'Outcome']
bounds = {}
for col in feature_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    df_clean[col] = df_clean[col].clip(lower=lo, upper=hi)
    bounds[col] = [lo, hi]



X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(
        random_state=42,
        class_weight='balanced'   
    ))
])
print(pipeline)

pipeline.fit(X_train, y_train)

train_preds = pipeline.predict(X_train)
train_acc = accuracy_score(y_train, train_preds)


rf = pipeline.named_steps['classifier']
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

cv_metrics = {}
for metric in ['accuracy', 'f1', 'roc_auc', 'precision', 'recall']:
    scores = cross_val_score(pipeline, X_train, y_train, cv=skf,
                             scoring=metric, n_jobs=-1)
    cv_metrics[metric] = scores
    print(f'{metric:12s}: {scores.mean():.4f} ± {scores.std():.4f}  '
          f'[{scores.min():.4f} – {scores.max():.4f}]')
    
param_grid = {
    'classifier__n_estimators':    [100, 200, 300],
    'classifier__max_depth':       [None, 5, 10, 15],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__max_features':    ['sqrt', 'log2'],
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='roc_auc',     # AUC is the right metric for imbalanced binary classification
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print(f'Total combinations: {3*4*3*2} = 72 fits × 5 folds = 360 evaluations')
grid_search.fit(X_train, y_train)

print(f' Best ROC-AUC (CV): {grid_search.best_score_:.4f}')
print(f'Best parameters:')
for k, v in grid_search.best_params_.items():
    print(f'  {k}: {v}')

best_model = grid_search.best_estimator_

print('=' * 55)
print('  BEST MODEL SELECTED')
print('=' * 55)
print(f'  Algorithm     : RandomForestClassifier')
print(f'  Selection criterion: Highest ROC-AUC on 5-fold CV')
print(f'  CV ROC-AUC    : {grid_search.best_score_:.4f}')
print()
best_rf_params = grid_search.best_params_
print('  Optimal hyperparameters:')
for k, v in best_rf_params.items():
    print(f'    {k.replace("classifier__", ""):25s}: {v}')
print('=' * 55)

joblib.dump(best_model, 'best_diabetes_model.pkl')

import json
with open('feature_columns.json', 'w') as f:
    json.dump(list(X.columns), f)
print('\nModel saved → best_diabetes_model.pkl')
print('Feature list saved → feature_columns.json')


