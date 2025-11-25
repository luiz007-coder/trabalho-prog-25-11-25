import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# Criar diretórios
os.makedirs('reports/diagrams', exist_ok=True)

def criar_diagrama_v1():
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    ax.text(5, 7.5, 'DIAGRAMA V1 - FLUXO COMPLETO', ha='center', va='center', fontsize=16, fontweight='bold')
    
    blocos = [
        (1, 6.5, 1.8, 0.6, 'Dados Brutos\nTelco Churn.csv'),
        (3, 6.5, 1.8, 0.6, 'Limpeza e EDA'),
        (5, 6.5, 1.8, 0.6, 'Feature Engineering'),
        (7, 6.5, 1.8, 0.6, 'Split Dados\n80-10-10'),
        (1, 5, 1.8, 0.6, 'Pre-processamento'),
        (3, 5, 1.8, 0.6, 'Modelo Baseline'),
        (5, 5, 1.8, 0.6, 'HistGradientBoosting'),
        (7, 5, 1.8, 0.6, 'Avaliacao'),
        (4, 3.5, 2, 0.6, 'Modelo Final')
    ]
    
    for x, y, w, h, text in blocos:
        rect = patches.Rectangle((x, y), w, h, linewidth=1, edgecolor='black', facecolor='lightblue', alpha=0.7)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=8)
    
    setas = [
        (2.8, 6.5, 3, 6.5), (4.8, 6.5, 5, 6.5), (6.8, 6.5, 7, 6.5),
        (7, 6.2, 7, 5.8), (5, 5.7, 5, 5.2), (3, 5.7, 3, 5.2), (1, 5.7, 1, 5.2),
        (2.8, 5, 3, 5), (4.8, 5, 5, 5), (6.8, 5, 7, 5),
        (7, 4.7, 7, 4.3), (5, 4.7, 5, 4.3), (3, 4.7, 3, 4.3), (1, 4.7, 1, 4.3),
        (2.8, 3.5, 4, 3.5)
    ]
    
    for x1, y1, x2, y2 in setas:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', lw=1))
    
    plt.savefig('reports/diagrams/diagrama_v1.png', dpi=300, bbox_inches='tight')
    print("Diagrama V1 salvo")

def criar_diagrama_v2():
    diagrama = """
graph TD
    A[Dados Brutos] --> B[Limpeza]
    B --> C[Feature Engineering]
    C --> D[Split Dados]
    
    D --> E[Treino 80%]
    D --> F[Validacao 10%]
    D --> G[Teste 10%]
    
    E --> H[Pre-processamento]
    H --> I[HistGradientBoosting]
    
    I --> J[Loop de Treino]
    J --> K[Calcular Metricas]
    K --> L{Early Stopping?}
    L -->|Nao| J
    L -->|Sim| M[Parar Treino]
    
    F --> N[Validacao Cruzada]
    N --> O[Grid Search]
    O --> P[Melhores Hiperparametros]
    
    P --> Q[Re-treinar]
    M --> Q
    
    Q --> R[Modelo Final]
    G --> S[Avaliacao Final]
    R --> S
    
    S --> T[Metricas]
    T --> U[ROC-AUC]
    T --> V[Matriz Confusao]
    
    S --> W[Analise Features]
    W --> X[Salvar Modelo]
    X --> Y[model.pkl]
    
    style I fill:#ccffcc
    style O fill:#ffffcc
    style R fill:#ccffff
"""
    
    with open('reports/diagrams/diagrama_v2.mmd', 'w') as f:
        f.write(diagrama)
    print("Diagrama V2 salvo")

def criar_diagrama_final():
    diagrama = """
graph TD
    A[Dataset Telco Churn] --> B[Limpeza]
    B --> C[Feature Engineering]
    C --> D[Split 80-10-10]
    
    D --> E[Treino]
    D --> F[Validacao]
    D --> G[Teste]
    
    E --> H[Pre-processamento]
    H --> I[HistGradientBoosting]
    
    I --> J[Early Stopping]
    J --> K[Modelo Intermediario]
    
    F --> L[Grid Search CV]
    L --> M[Melhores Parametros]
    
    M --> N[Modelo Final]
    K --> N
    
    G --> O[Avaliacao]
    N --> O
    
    O --> P[Resultados]
    P --> Q[ROC-AUC]
    P --> R[Accuracy]
    P --> S[F1-Score]
    
    O --> T[Analises]
    T --> U[Feature Importance]
    T --> V[Threshold Optimo]
    
    T --> W[Salvar Artefatos]
    W --> X[model.pkl]
    W --> Y[preprocessing.pkl]
    
    style I fill:#e6f3ff
    style L fill:#fff0e6
    style N fill:#e6ffe6
"""
    
    with open('reports/diagrams/diagrama_final.mmd', 'w') as f:
        f.write(diagrama)
    print("Diagrama Final salvo")

if __name__ == "__main__":
    criar_diagrama_v1()
    criar_diagrama_v2()
    criar_diagrama_final()
    print("Todos os diagramas criados com sucesso")