import os
import pandas as pd
import matplotlib.pyplot as plt

logs_dir = '/Users/namita/College/SEM7/Dataprivacy/project/FedDrift/experimentation/logs'
figures_dir = '/Users/namita/College/SEM7/Dataprivacy/project/FedDrift/experimentation/figures'

df_exp6 = pd.read_json(os.path.join(logs_dir, 'exp6.jsonl'), lines=True)

if not df_exp6.empty:
    plt.figure(figsize=(10, 6))
    
    proposed = df_exp6[df_exp6['strategy'] == 'proposed']
    exp = df_exp6[df_exp6['strategy'] == 'exp']
    hard = df_exp6[df_exp6['strategy'] == 'hard']
    
    # Plot with varying thicknesses and styles so overlapping lines are visible
    plt.plot(proposed['round'], proposed['ood_f1'], label='Proposed (Inverse Weighting)', color='blue', linewidth=8, alpha=0.3, marker='s', markersize=10)
    plt.plot(exp['round'], exp['ood_f1'], label='Exponential Decay', color='green', linewidth=4, alpha=0.6, marker='P', markersize=8)
    plt.plot(hard['round'], hard['ood_f1'], label='Hard Thresholding', color='red', linewidth=2, linestyle='--', marker='o')
    
    plt.title('Experiment 6: Weighting Formula Ablation (OOD F1)')
    plt.ylabel('OOD Macro F1-Score')
    plt.xlabel('Communication Round')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(figures_dir, 'exp6_ablation.png'), dpi=300, bbox_inches='tight')
    print("Plot 6 successfully regenerated.")
