import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read the sensitivity analysis results
df = pd.read_csv('sensitivity_results.csv')

# Set the professional style
plt.style.use('default')
sns.set_theme(style="ticks")
plt.rcParams.update({
    'font.size': 14,
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.dpi': 300,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.7,
    'axes.spines.top': True,
    'axes.spines.right': True,
    'figure.constrained_layout.use': True
})

# Metrics to plot
metrics = ['Accuracy', 'AUC', 'Precision', 'Recall', 'F1']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

# Create a figure with 2x3 subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Get unique datasets
datasets = df['Dataset'].unique()

# First row: Kernel Size effects
for col, dataset in enumerate(datasets):
    dataset_df = df[df['Dataset'] == dataset]
    kernel_metrics = dataset_df.groupby('Kernel Size')[metrics].mean()
    
    for metric, color in zip(metrics, colors):
        axes[0, col].plot(kernel_metrics.index, kernel_metrics[metric], 
                         marker='o', label=metric, color=color, linewidth=2)
    axes[0, col].set_xlabel('Kernel Size')
    axes[0, col].set_ylabel('Performance')
    axes[0, col].grid(True, linestyle='--', alpha=0.7)
    axes[0, col].set_title(f'{dataset}')
    axes[0, col].legend(loc='upper right')

# Second row: Feature Dimension effects
for col, dataset in enumerate(datasets):
    dataset_df = df[df['Dataset'] == dataset]
    dim_metrics = dataset_df.groupby('Feature Dimension')[metrics].mean()
    
    for metric, color in zip(metrics, colors):
        axes[1, col].plot(dim_metrics.index, dim_metrics[metric], 
                         marker='o', label=metric, color=color, linewidth=2)
    axes[1, col].set_xlabel('Feature Dimension')
    axes[1, col].set_ylabel('Performance')
    axes[1, col].grid(True, linestyle='--', alpha=0.7)
    axes[1, col].legend(loc='upper right')

# Add row labels
fig.text(0.02, 0.75, 'Effect of Kernel Size', fontsize=16, rotation=90)
fig.text(0.02, 0.25, 'Effect of Feature Dimension', fontsize=16, rotation=90)

# Adjust layout and save
plt.savefig('sensitivity_analysis_all.pdf', bbox_inches='tight', dpi=300)
plt.close()