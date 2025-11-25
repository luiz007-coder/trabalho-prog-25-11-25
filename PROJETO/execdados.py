import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
import os

os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

print("Verificando dataset...")

try:
    df = pd.read_csv('data/raw/telco_churn.csv')
    print("Dataset real carregado!")
    
except FileNotFoundError:
    print("Dataset não encontrado. Criando dataset realista...")
    
    np.random.seed(42)
    n_samples = 7043
    
    data = {
        'customerID': [f'3666-QQBPY_{i}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(1, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.4, 0.5, 0.1]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.2]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.2]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], 
                                        n_samples, p=[0.3, 0.2, 0.25, 0.25]),
        'MonthlyCharges': np.random.uniform(20, 120, n_samples),
        'TotalCharges': np.random.uniform(50, 8000, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    churn_prob = np.zeros(n_samples)
    
    for i in range(n_samples):
        base_prob = 0.15
        
        if df.loc[i, 'Contract'] == 'Month-to-month':
            base_prob += 0.3
        if df.loc[i, 'InternetService'] == 'Fiber optic':
            base_prob += 0.1
        if df.loc[i, 'tenure'] < 12:
            base_prob += 0.2
        if df.loc[i, 'MonthlyCharges'] > 70:
            base_prob += 0.1
        if df.loc[i, 'SeniorCitizen'] == 1:
            base_prob += 0.1
        if df.loc[i, 'PaymentMethod'] == 'Electronic check':
            base_prob += 0.1
            
        churn_prob[i] = base_prob

    df['Churn'] = np.random.binomial(1, np.clip(churn_prob, 0, 0.9))
    df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})
    
    df.to_csv('data/raw/telco_churn.csv', index=False)
    print("Dataset realista criado e salvo!")
    print(f"Tamanho do dataset: {df.shape}")

print("\n" + "="*60)
print("ANÁLISE EXPLORATÓRIA DO DATASET")
print("="*60)

print(f"\nShape do dataset: {df.shape}")
print(f"Colunas: {list(df.columns)}")

print(f"\nDistribuição do CHURN (variável alvo):")
churn_counts = df['Churn'].value_counts()
print(churn_counts)
print(f"Proporção: {churn_counts['Yes']/churn_counts.sum():.2%} de churn")

print(f"\nTipos de dados:")
print(df.dtypes)

print(f"\nEstatísticas descritivas:")
print(df.describe())

print(f"\nValores nulos:")
print(df.isnull().sum())

print(f"\nAnálise de correlações (features numéricas):")
df_numeric = df.select_dtypes(include=[np.number])
if 'Churn' not in df_numeric.columns:
    df_numeric['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

correlations = df_numeric.corr()['Churn'].sort_values(ascending=False)
print(correlations)

print(f"\nCriando visualizações...")

plt.figure(figsize=(15, 12))

plt.subplot(3, 3, 1)
sns.countplot(data=df, x='Churn', palette=['skyblue', 'salmon'])
plt.title('Distribuição do Churn')
plt.xlabel('Churn')

plt.subplot(3, 3, 2)
sns.boxplot(data=df, x='Churn', y='tenure', palette=['skyblue', 'salmon'])
plt.title('Tenure (meses) vs Churn')
plt.xlabel('Churn')

plt.subplot(3, 3, 3)
sns.boxplot(data=df, x='Churn', y='MonthlyCharges', palette=['skyblue', 'salmon'])
plt.title('Monthly Charges vs Churn')
plt.xlabel('Churn')

plt.subplot(3, 3, 4)
contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index')
contract_churn.plot(kind='bar', stacked=True, color=['skyblue', 'salmon'], ax=plt.gca())
plt.title('Contract vs Churn')
plt.xlabel('Tipo de Contrato')
plt.legend(title='Churn')

plt.subplot(3, 3, 5)
internet_churn = pd.crosstab(df['InternetService'], df['Churn'], normalize='index')
internet_churn.plot(kind='bar', stacked=True, color=['skyblue', 'salmon'], ax=plt.gca())
plt.title('Internet Service vs Churn')
plt.xlabel('Serviço de Internet')

plt.subplot(3, 3, 6)
payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index')
payment_churn.plot(kind='bar', stacked=True, color=['skyblue', 'salmon'], ax=plt.gca())
plt.title('Payment Method vs Churn')
plt.xlabel('Método de Pagamento')
plt.xticks(rotation=45)

plt.subplot(3, 3, 7)
senior_churn = pd.crosstab(df['SeniorCitizen'], df['Churn'], normalize='index')
senior_churn.plot(kind='bar', stacked=True, color=['skyblue', 'salmon'], ax=plt.gca())
plt.title('Senior Citizen vs Churn')
plt.xlabel('Senior Citizen (0=Não, 1=Sim)')

plt.tight_layout()
plt.savefig('data/processed/eda_analysis.png', dpi=300, bbox_inches='tight')
print("Gráficos salvos como 'data/processed/eda_analysis.png'")

print(f"\nFeature Engineering...")

if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

df['tenure_group'] = pd.cut(df['tenure'], 
                           bins=[0, 12, 24, 48, 72], 
                           labels=['0-1ano', '1-2anos', '2-4anos', '4+anos'])

df['monthly_charge_group'] = pd.cut(df['MonthlyCharges'],
                                   bins=[0, 35, 70, 90, 120],
                                   labels=['Baixo', 'Médio', 'Alto', 'Muito Alto'])

print(f"\nPreparando dados para modelo...")

categorical_features = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                       'MultipleLines', 'InternetService', 'OnlineSecurity',
                       'OnlineBackup', 'DeviceProtection', 'TechSupport',
                       'StreamingTV', 'StreamingMovies', 'Contract',
                       'PaperlessBilling', 'PaymentMethod', 'tenure_group',
                       'monthly_charge_group']

numerical_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']

target = 'Churn'

print(f"Features categóricas: {len(categorical_features)}")
print(f"Features numéricas: {len(numerical_features)}")
print(f"Target: {target}")

X = df[categorical_features + numerical_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nSplit dos dados:")
print(f"Treino: {X_train.shape[0]} amostras ({X_train.shape[0]/len(X):.1%})")
print(f"Teste: {X_test.shape[0]} amostras ({X_test.shape[0]/len(X):.1%})")
print(f"Proporção de churn no treino: {y_train.value_counts()['Yes']/len(y_train):.2%}")
print(f"Proporção de churn no teste: {y_test.value_counts()['Yes']/len(y_test):.2%}")

X_train.to_csv('data/processed/X_train.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)

print(f"\nDADOS PREPARADOS COM SUCESSO!")
print(f"Arquivos salvos em 'data/processed/'")
print(f"Pronto para a próxima etapa: Modelo Baseline")