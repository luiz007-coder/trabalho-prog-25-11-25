import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, learning_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import joblib

X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv')['Churn']
y_test = pd.read_csv('data/processed/y_test.csv')['Churn']

y_train_num = y_train.map({'Yes': 1, 'No': 0})
y_test_num = y_test.map({'Yes': 1, 'No': 0})

def reduce_cardinality(df):
    df_processed = df.copy()
    categorical_features = df.select_dtypes(include=['object']).columns
    
    for col in categorical_features:
        value_counts = df[col].value_counts()
        if len(value_counts) > 10:
            top_categories = value_counts.head(9).index
            df_processed[col] = df[col].apply(lambda x: x if x in top_categories else 'Other')
    
    return df_processed

X_train_processed = reduce_cardinality(X_train)
X_test_processed = reduce_cardinality(X_test)

categorical_features = X_train_processed.select_dtypes(include=['object']).columns.tolist()
numerical_features = X_train_processed.select_dtypes(include=[np.number]).columns.tolist()

label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X_train_processed[col] = le.fit_transform(X_train_processed[col].astype(str))
    X_test_processed[col] = le.transform(X_test_processed[col].astype(str))
    label_encoders[col] = le

param_grid = {
    'learning_rate': [0.05, 0.1],
    'max_iter': [100, 200],
    'max_leaf_nodes': [31, 63],
    'min_samples_leaf': [20, 50],
    'l2_regularization': [0.1, 1.0],
}

hgb = HistGradientBoostingClassifier(
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42,
    categorical_features=categorical_features
)

grid_search = GridSearchCV(
    hgb, param_grid, 
    cv=3, 
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_processed, y_train_num)

best_params = grid_search.best_params_
print(f"Melhores parametros: {best_params}")
print(f"Melhor score (ROC-AUC): {grid_search.best_score_:.4f}")

final_model = grid_search.best_estimator_

y_pred_final = final_model.predict(X_test_processed)
y_pred_proba_final = final_model.predict_proba(X_test_processed)[:, 1]

test_accuracy = final_model.score(X_test_processed, y_test_num)
test_roc_auc = roc_auc_score(y_test_num, y_pred_proba_final)

print(f"Acuracia teste: {test_accuracy:.4f}")
print(f"ROC-AUC teste: {test_roc_auc:.4f}")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
train_sizes, train_scores, test_scores = learning_curve(
    final_model, X_train_processed, y_train_num,
    cv=3, scoring='roc_auc', train_sizes=np.linspace(0.1, 1.0, 5)
)

plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label='Treino')
plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', label='Validacao')
plt.xlabel('Tamanho do Conjunto de Treino')
plt.ylabel('ROC-AUC Score')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
feature_names = categorical_features + numerical_features

try:
    importances = final_model.feature_importances_
except AttributeError:
    try:
        from sklearn.inspection import permutation_importance
        result = permutation_importance(final_model, X_test_processed, y_test_num, n_repeats=10, random_state=42)
        importances = result.importances_mean
    except:
        importances = np.ones(len(feature_names)) / len(feature_names)
        print("Usando importancias uniformes como fallback")

indices = np.argsort(importances)[-10:]

plt.barh(range(len(indices)), importances[indices], color='lightblue')
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.title('Top 10 Features - Modelo Final')
plt.xlabel('Importancia')

plt.tight_layout()
plt.savefig('data/processed/tuning_results.png', dpi=300, bbox_inches='tight')

model_artifacts = {
    'model': final_model,
    'label_encoders': label_encoders,
    'best_params': best_params,
    'feature_names': feature_names,
    'performance': {
        'test_accuracy': test_accuracy,
        'test_roc_auc': test_roc_auc
    }
}

joblib.dump(model_artifacts, 'models/final_tuned_model.pkl')

print(classification_report(y_test_num, y_pred_final, target_names=['No Churn', 'Churn']))

print(f"Resumo do modelo final:")
print(f"ROC-AUC validacao: {grid_search.best_score_:.4f}")
print(f"ROC-AUC teste: {test_roc_auc:.4f}")
print(f"Acuracia teste: {test_accuracy:.4f}")
print(f"Numero de iteracoes: {final_model.n_iter_}")