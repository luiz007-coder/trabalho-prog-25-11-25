import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve
from sklearn.ensemble import HistGradientBoostingClassifier
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

X_train = pd.read_csv('data/processed/X_train.csv')
y_train = pd.read_csv('data/processed/y_train.csv')['Churn']
y_train_num = y_train.map({'Yes': 1, 'No': 0})

categorical_features = X_train.select_dtypes(include=['object']).columns
numerical_features = X_train.select_dtypes(include=[np.number]).columns

label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col].astype(str))
    label_encoders[col] = le

scaler = StandardScaler()
X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])

model = HistGradientBoostingClassifier(random_state=42, early_stopping=True)
train_sizes, train_scores, test_scores = learning_curve(
    model, X_train, y_train_num, cv=3, scoring='roc_auc',
    train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color='blue', label='Treino')
plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color='red', label='Validação')
plt.fill_between(train_sizes, 
                 np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                 np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1, color='blue')
plt.fill_between(train_sizes, 
                 np.mean(test_scores, axis=1) - np.std(test_scores, axis=1),
                 np.mean(test_scores, axis=1) + np.std(test_scores, axis=1), alpha=0.1, color='red')
plt.xlabel('Tamanho do Conjunto de Treino')
plt.ylabel('ROC-AUC Score')
plt.title('Learning Curves - HistGradientBoosting')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('reports/analyses/learning_curves.png', dpi=300, bbox_inches='tight')
print("Learning Curves salvo")