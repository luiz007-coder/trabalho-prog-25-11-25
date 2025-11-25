import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import time
import os

print("INICIANDO MODELAGEM")
print("=" * 60)

os.makedirs('models', exist_ok=True)

print("📥 Carregando dados processados...")
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv')['Churn']
y_test = pd.read_csv('data/processed/y_test.csv')['Churn']

print(f"Dimensões:")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

y_train_num = y_train.map({'Yes': 1, 'No': 0})
y_test_num = y_test.map({'Yes': 1, 'No': 0})

print(f"\nREDUZINDO CARDINALIDADE DAS FEATURES...")

def reduce_cardinality(df):
    df_processed = df.copy()
    
    categorical_features = df.select_dtypes(include=['object']).columns
    
    for col in categorical_features:
        value_counts = df[col].value_counts()
        
        if len(value_counts) > 10:
            top_categories = value_counts.head(9).index
            df_processed[col] = df[col].apply(
                lambda x: x if x in top_categories else 'Other'
            )
            print(f"  {col}: {len(value_counts)} → {len(df_processed[col].unique())} categorias")
    
    return df_processed

X_train_processed = reduce_cardinality(X_train)
X_test_processed = reduce_cardinality(X_test)

categorical_features = X_train_processed.select_dtypes(include=['object']).columns.tolist()
numerical_features = X_train_processed.select_dtypes(include=[np.number]).columns.tolist()

print(f"\nFeatures após redução:")
print(f"Categóricas ({len(categorical_features)}): {categorical_features}")
print(f"Numéricas ({len(numerical_features)}): {numerical_features}")

print(f"\nCardinalidade das features categóricas:")
for col in categorical_features:
    n_categories = X_train_processed[col].nunique()
    print(f"  {col}: {n_categories} categorias")

print(f"\nConfigurando pré-processamento...")

X_train_hgb = X_train_processed.copy()
X_test_hgb = X_test_processed.copy()

label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X_train_hgb[col] = le.fit_transform(X_train_processed[col].astype(str))
    X_test_hgb[col] = le.transform(X_test_processed[col].astype(str))
    label_encoders[col] = le

scaler = StandardScaler()
X_train_hgb[numerical_features] = scaler.fit_transform(X_train_hgb[numerical_features])
X_test_hgb[numerical_features] = scaler.transform(X_test_hgb[numerical_features])

print(f"\nTREINANDO MODELOS BASELINE...")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'HistGradientBoosting': HistGradientBoostingClassifier(
        random_state=42,
        max_iter=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=0
    )
}

results = {}

for name, model in models.items():
    print(f"\n--- Treinando {name} ---")
    start_time = time.time()
    
    if name == 'HistGradientBoosting':
        X_train_model = X_train_hgb
        X_test_model = X_test_hgb
    else:
        X_train_model = X_train_processed
        X_test_model = X_test_processed

        if categorical_features:
            X_train_model = pd.get_dummies(X_train_model, columns=categorical_features, drop_first=True)
            X_test_model = pd.get_dummies(X_test_model, columns=categorical_features, drop_first=True)

            missing_cols = set(X_train_model.columns) - set(X_test_model.columns)
            for col in missing_cols:
                X_test_model[col] = 0
            X_test_model = X_test_model[X_train_model.columns]

        scaler_all = StandardScaler()
        numeric_cols = X_train_model.select_dtypes(include=[np.number]).columns
        X_train_model[numeric_cols] = scaler_all.fit_transform(X_train_model[numeric_cols])
        X_test_model[numeric_cols] = scaler_all.transform(X_test_model[numeric_cols])
    
    model.fit(X_train_model, y_train_num)

    y_pred = model.predict(X_test_model)
    y_pred_proba = model.predict_proba(X_test_model)[:, 1]

    train_score = model.score(X_train_model, y_train_num)
    test_score = model.score(X_test_model, y_test_num)
    roc_auc = roc_auc_score(y_test_num, y_pred_proba)
    
    cv_scores = cross_val_score(model, X_train_model, y_train_num, cv=3, scoring='roc_auc')
    
    training_time = time.time() - start_time
    
    results[name] = {
        'model': model,
        'train_score': train_score,
        'test_score': test_score,
        'roc_auc': roc_auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'training_time': training_time,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'feature_names': X_train_model.columns.tolist() if name != 'HistGradientBoosting' else list(categorical_features + numerical_features)
    }
    
    print(f"{name} treinado em {training_time:.2f}s")
    print(f"   Acurácia: Treino={train_score:.3f}, Teste={test_score:.3f}")
    print(f"   ROC-AUC: {roc_auc:.3f}")
    print(f"   CV ROC-AUC: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")

print(f"\nCOMPARAÇÃO DOS MODELOS")
print("=" * 50)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train_Accuracy': [results[name]['train_score'] for name in results],
    'Test_Accuracy': [results[name]['test_score'] for name in results],
    'ROC_AUC': [results[name]['roc_auc'] for name in results],
    'CV_ROC_AUC': [results[name]['cv_mean'] for name in results],
    'Training_Time': [results[name]['training_time'] for name in results]
})

print(comparison_df.round(3))

plt.figure(figsize=(15, 10))

plt.subplot(2, 3, 1)
models_names = list(results.keys())
roc_auc_scores = [results[name]['roc_auc'] for name in models_names]
colors = ['skyblue', 'lightgreen', 'salmon']
bars = plt.bar(models_names, roc_auc_scores, color=colors)
plt.title('Comparação ROC-AUC')
plt.ylabel('ROC-AUC Score')
plt.xticks(rotation=45)
plt.ylim(0, 1)
for bar, score in zip(bars, roc_auc_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{score:.3f}', ha='center', va='bottom')

plt.subplot(2, 3, 2)
for name, color in zip(models_names, colors):
    fpr, tpr, _ = roc_curve(y_test_num, results[name]['y_pred_proba'])
    plt.plot(fpr, tpr, color=color, label=f'{name} (AUC = {results[name]["roc_auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Classificador Aleatório')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Curvas ROC')
plt.legend()

plt.subplot(2, 3, 3)
training_times = [results[name]['training_time'] for name in models_names]
bars = plt.bar(models_names, training_times, color=colors)
plt.title('Tempo de Treinamento')
plt.ylabel('Segundos')
plt.xticks(rotation=45)
for bar, time_val in zip(bars, training_times):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{time_val:.2f}s', ha='center', va='bottom')

plt.subplot(2, 3, 4)
cm = confusion_matrix(y_test_num, results['HistGradientBoosting']['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Churn', 'Churn'], 
            yticklabels=['No Churn', 'Churn'])
plt.title('Matriz Confusão - HistGradientBoosting')
plt.ylabel('Real')
plt.xlabel('Predito')

plt.subplot(2, 3, 5)
try:
    hgb_model = results['HistGradientBoosting']['model']
    feature_names = categorical_features + numerical_features
    
    importances = hgb_model.feature_importances_

    indices = np.argsort(importances)[-10:]
    
    plt.barh(range(len(indices)), importances[indices], color='lightblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.title('Top 10 Features - HistGradientBoosting')
    plt.xlabel('Importância')
except Exception as e:
    plt.text(0.5, 0.5, f'Feature Importance\nErro: {str(e)}', 
             ha='center', va='center', transform=plt.gca().transAxes)
    plt.title('Feature Importance')

plt.tight_layout()
plt.savefig('data/processed/model_comparison_fixed.png', dpi=300, bbox_inches='tight')
print(f"\nGráficos salvos como 'data/processed/model_comparison_fixed.png'")

best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
best_model = results[best_model_name]['model']

print(f"\nMELHOR MODELO: {best_model_name}")
print(f"   ROC-AUC: {results[best_model_name]['roc_auc']:.3f}")

model_artifacts = {
    'model': best_model,
    'label_encoders': label_encoders,
    'scaler': scaler,
    'feature_names': categorical_features + numerical_features
}

joblib.dump(model_artifacts, 'models/best_model_artifacts.pkl')
print("Modelo e artefatos salvos como 'models/best_model_artifacts.pkl'")

print(f"\nRELATÓRIO DETALHADO - HistGradientBoosting")
print("=" * 50)

hgb_result = results['HistGradientBoosting']
print(classification_report(y_test_num, hgb_result['y_pred'], 
                          target_names=['No Churn', 'Churn']))

print(f"\nDETALHES DO HISTGRADIENTBOOSTING:")
hgb_model = results['HistGradientBoosting']['model']
print(f"   Número de iterações: {hgb_model.n_iter_}")
print(f"   Número de features: {len(categorical_features + numerical_features)}")

print(f"\nPRÓXIMOS PASSOS PARA TUNING:")
print("1. Busca em grade de hiperparâmetros")
print("2. Testar diferentes learning rates")
print("3. Ajustar max_depth e min_samples_leaf")
print("4. Implementar class weights para desbalanceamento")

results_df = pd.DataFrame({
    'model': list(results.keys()),
    'test_accuracy': [results[name]['test_score'] for name in results],
    'roc_auc': [results[name]['roc_auc'] for name in results],
    'training_time': [results[name]['training_time'] for name in results]
})
results_df.to_csv('data/processed/baseline_results.csv', index=False)
print(f"\nResultados salvos em 'data/processed/baseline_results.csv'")