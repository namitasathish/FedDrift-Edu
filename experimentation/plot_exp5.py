import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logs_dir = '/Users/namita/College/SEM7/Dataprivacy/project/FedDrift/experimentation/logs'
figures_dir = '/Users/namita/College/SEM7/Dataprivacy/project/FedDrift/experimentation/figures'

df_exp5 = pd.read_json(os.path.join(logs_dir, 'exp5.jsonl'), lines=True)

if not df_exp5.empty:
    plt.figure(figsize=(8, 5))
    
    fedavg = df_exp5[df_exp5['strategy'] == 'FedAvg']
    feddrift = df_exp5[df_exp5['strategy'] == 'FedDrift']
    
    plt.plot(fedavg['round'], fedavg['explanation_drift'], label='FedAvg', color='blue', linewidth=6, alpha=0.3, marker='s', markersize=10)
    plt.plot(feddrift['round'], feddrift['explanation_drift'], label='FedDrift', color='red', linewidth=2, linestyle='--', marker='o')
    
    plt.title('Experiment 5: Explanation Drift over Rounds')
    plt.ylabel('Explanation Drift (Cosine Distance)')
    plt.xlabel('Communication Round')
    plt.legend()
    plt.savefig(os.path.join(figures_dir, 'exp5_explanation_drift.png'), dpi=300, bbox_inches='tight')
    print("Plot successfully regenerated.")
