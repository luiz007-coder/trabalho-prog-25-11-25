import os
import subprocess

print("Diagramas disponíveis:")
for file in os.listdir('eda_analysis.png'):
    print(f"📄 {file}")

caminho = 'data/processed/precision_recall_curve.png'
if os.path.exists(caminho):
    subprocess.run(['start', caminho], shell=True)
    print("Diagrama aberto!")
else:
    print("Diagrama não encontrado")