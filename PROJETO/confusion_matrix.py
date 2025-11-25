import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns

def generate_confusion_matrix(y_true, y_pred, model_name="Modelo Final", normalize=True):

    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title_suffix = ' (Normalizada)'
    else:
        fmt = 'd'
        title_suffix = ''
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    
    plt.xlabel('Predição')
    plt.ylabel('Real')
    plt.title(f'Matriz de Confusão - {model_name}{title_suffix}')
    
    plt.tight_layout()
    plt.savefig('data/processed/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    if normalize:
        generate_confusion_matrix(y_true, y_pred, model_name, normalize=False)
    
    print("Matriz de Confusão salva!")
    
    return cm