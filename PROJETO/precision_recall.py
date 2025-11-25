import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import numpy as np
import pandas as pd

def generate_precision_recall_curve_fixed(y_true, y_pred_proba, model_name="Modelo Final"):

    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    average_precision = average_precision_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(10, 6))
    plt.plot(recall, precision, color='blue', linewidth=2, 
             label=f'Curva PR (AP = {average_precision:.3f})')

    f1_scores = []
    for i in range(len(thresholds)):
        current_f1 = 2 * (precision[i] * recall[i]) / (precision[i] + recall[i] + 1e-8)
        f1_scores.append(current_f1)
    
    if len(f1_scores) > 0:
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        
        plt.plot(recall[optimal_idx], precision[optimal_idx], 'ro', markersize=8, 
                 label=f'Threshold Ótimo: {optimal_threshold:.3f}\nRecall: {recall[optimal_idx]:.2f}, Precision: {precision[optimal_idx]:.2f}')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Curva Precision-Recall - {model_name}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    print(f"Curva Precision-Recall salva como 'precision_recall_curve.png'")
    print(f"Average Precision: {average_precision:.4f}")
    
    if len(f1_scores) > 0:
        print(f"Threshold ótimo: {optimal_threshold:.4f}")
        print(f"F1-Score máximo: {f1_scores[optimal_idx]:.4f}")
    
    return optimal_threshold if len(f1_scores) > 0 else 0.5