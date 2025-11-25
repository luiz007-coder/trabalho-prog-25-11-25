import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib
import os

os.makedirs('reports/analyses', exist_ok=True)

print("ANALISES FINAIS")
print("=" * 50)

def main():
    try:
        X_test = pd.read_csv('data/processed/X_test.csv')
        y_test = pd.read_csv('data/processed/y_test.csv')['Churn']
        y_test_num = y_test.map({'Yes': 1, 'No': 0})
        print("Dados carregados")
    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return

    try:
        model_artifacts = joblib.load('models/final_tuned_model.pkl')
        model = model_artifacts['model']
        print("Modelo final carregado")
    except:
        try:
            model_artifacts = joblib.load('models/best_model_artifacts.pkl')
            model = model_artifacts['model']
            print("Modelo baseline carregado")
        except Exception as e:
            print(f"Erro ao carregar modelo: {e}")
            return

    def preprocess_data(X, label_encoders=None):
        X_proc = X.copy()
        
        categorical_features = X.select_dtypes(include=['object']).columns
        for col in categorical_features:
            value_counts = X[col].value_counts()
            if len(value_counts) > 15:
                top_categories = value_counts.head(14).index
                X_proc[col] = X[col].apply(
                    lambda x: x if x in top_categories else 'Other'
                )
        
        if label_encoders:
            for col in categorical_features:
                if col in label_encoders:
                    try:
                        valid_values = set(label_encoders[col].classes_)
                        X_proc[col] = X_proc[col].apply(
                            lambda x: x if x in valid_values else label_encoders[col].classes_[0]
                        )
                        X_proc[col] = label_encoders[col].transform(X_proc[col].astype(str))
                    except Exception as e:
                        print(f"Erro no encoding de {col}: {e}")
                        X_proc[col] = 0
        else:
            X_proc = pd.get_dummies(X_proc, columns=categorical_features, drop_first=True)
        
        return X_proc

    label_encoders = model_artifacts.get('label_encoders', {})
    
    if hasattr(model, '__class__') and 'HistGradientBoosting' in str(model.__class__):
        print("Usando Label Encoding para HistGradientBoosting")
        X_test_processed = preprocess_data(X_test, label_encoders)
    else:
        print("Usando One-Hot Encoding para outros modelos")
        X_test_processed = preprocess_data(X_test)

        try:
            if hasattr(model, 'feature_names_in_'):
                missing_cols = set(model.feature_names_in_) - set(X_test_processed.columns)
                for col in missing_cols:
                    X_test_processed[col] = 0
                X_test_processed = X_test_processed[model.feature_names_in_]
        except:
            pass

    print(f"Shape dos dados processados: {X_test_processed.shape}")

    print("\n1. FEATURE IMPORTANCE")
    if hasattr(model, 'feature_importances_'):
        try:
            if hasattr(model, 'feature_names_in_'):
                feature_names = model.feature_names_in_
            else:
                feature_names = X_test_processed.columns.tolist()
            
            importances = model.feature_importances_
            
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print("Top 10 features:")
            print(importance_df.head(10))
            
            plt.figure(figsize=(10, 6))
            top_features = importance_df.head(10)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Importance')
            plt.title('Top 10 Feature Importance')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('reports/analyses/feature_importance.png', dpi=300, bbox_inches='tight')
            print("Feature importance salvo")
        except Exception as e:
            print(f"Erro no feature importance: {e}")

    print("\n2. ANALISE DE THRESHOLD")
    try:
        y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
        
        precisions, recalls, thresholds = precision_recall_curve(y_test_num, y_pred_proba)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
        optimal_idx = np.argmax(f1_scores[:-1])
        optimal_threshold = thresholds[optimal_idx]
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(thresholds, precisions[:-1], label='Precision')
        plt.plot(thresholds, recalls[:-1], label='Recall')
        plt.plot(thresholds, f1_scores[:-1], label='F1-Score')
        plt.axvline(optimal_threshold, color='red', linestyle='--', label=f'Optimal: {optimal_threshold:.3f}')
        plt.xlabel('Threshold')
        plt.ylabel('Score')
        plt.legend()
        plt.title('Scores vs Threshold')
        
        plt.subplot(1, 2, 2)
        plt.plot(recalls, precisions)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('reports/analyses/threshold_analysis.png', dpi=300, bbox_inches='tight')
        
        print(f"Threshold otimo: {optimal_threshold:.3f}")
        print(f"F1-Score no threshold otimo: {f1_scores[optimal_idx]:.3f}")

        print("\n3. METRICAS FINAIS")
        y_pred_optimal = (y_pred_proba >= optimal_threshold).astype(int)
        
        roc_auc = roc_auc_score(y_test_num, y_pred_proba)
        accuracy = (y_pred_optimal == y_test_num).mean()
        f1 = f1_score(y_test_num, y_pred_optimal)
        
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test_num, y_pred_optimal, target_names=['No Churn', 'Churn']))

        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test_num, y_pred_optimal)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Churn', 'Churn'], 
                    yticklabels=['No Churn', 'Churn'])
        plt.title('Confusion Matrix - Threshold Otimo')
        plt.ylabel('True')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('reports/analyses/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Matriz de confusao salva")

    except Exception as e:
        print(f"Erro nas metricas: {e}")
        try:
            y_pred = model.predict(X_test_processed)
            accuracy = (y_pred == y_test_num).mean()
            print(f"Accuracy (fallback): {accuracy:.4f}")
        except Exception as e2:
            print(f"Erro no fallback: {e2}")

    try:
        resultados = {
            'optimal_threshold': float(optimal_threshold) if 'optimal_threshold' in locals() else 0.5,
            'roc_auc': float(roc_auc) if 'roc_auc' in locals() else 0.0,
            'accuracy': float(accuracy) if 'accuracy' in locals() else 0.0,
            'f1_score': float(f1) if 'f1' in locals() else 0.0,
        }
        
        import json
        with open('reports/analyses/resultados_finais.json', 'w') as f:
            json.dump(resultados, f, indent=2)
        
        print("\nANALISES CONCLUIDAS")
        print("Resultados salvos em reports/analyses/")
    except Exception as e:
        print(f"Erro ao salvar resultados: {e}")

if __name__ == "__main__":
    main()