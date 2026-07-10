import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from math import pi

# Data setup (Using the values directly from the user's table)
data = {
    'Model': ['claude-haiku-4.5', 'deepseek-3.1', 'gemini-2.5-flash', 'glm4.5_flash', 'gpt5-mini', 'llama-4-scout', 'qwen3_14b', 'qwen3_32b', 'qwen3_max'],
    'avg_accuracy': [1.37, 1.83, 1.96, 1.57, 1.97, 1.43, 1.63, 1.63, 1.87],
    'avg_independence': [1.57, 1.83, 1.93, 1.7, 1.97, 1.5, 1.8, 1.87, 1.9],
    'avg_granularity': [1.53, 1.6, 1.77, 1.6, 1.77, 1.4, 1.57, 1.73, 1.73],
    'avg_relevancy': [1.6, 1.97, 1.93, 1.9, 1.97, 1.5, 1.37, 1.77, 1.93]
}

df = pd.DataFrame(data)

# Define categories and their order
categories = ['Accuracy', 'Independence', 'Granularity', 'Relevancy']
N = len(categories)

# Compute angle for each axis
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1] # Close the loop

# Colors
colors = [
    '#FF99AA', # claude
    '#E6B875', # deepseek
    '#C4C986', # gemini
    '#86C976', # glm
    '#99DDC8', # gpt5
    '#86C9D6', # llama
    '#86B8F5', # qwen 14b
    '#C8A2F5', # qwen 32b
    '#F5A2D6'  # qwen max
]

# Create figure
fig, axs = plt.subplots(3, 3, figsize=(18, 18), subplot_kw=dict(polar=True))
plt.subplots_adjust(wspace=0.4, hspace=0.4)
axs = axs.flatten()

# Fonts
title_font = {'weight': 'bold', 'size': 16}
label_font = {'weight': 'bold', 'size': 11}

for i, (index, row) in enumerate(df.iterrows()):
    ax = axs[i]
    
    # Get values
    values = [row['avg_accuracy'], row['avg_independence'], row['avg_granularity'], row['avg_relevancy']]
    values += values[:1]
    
    # Plot
    color = colors[i]
    ax.plot(angles, values, color=color, linewidth=2, linestyle='solid')
    ax.fill(angles, values, color=color, alpha=0.4)
    
    # Labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontdict=label_font)
    ax.tick_params(axis='x', pad=15)

    # Y-grids - Scale up to 2.0
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels(['0.5', '1.0', '1.5', '2.0'], color='grey', size=8)
    ax.set_ylim(0, 2.05) # Max is 2
    
    # Grid styling
    ax.grid(color='lightgrey', linestyle='--')
    ax.spines['polar'].set_visible(False)
    ax.spines['polar'].set_color('lightgrey')

    # Title
    ax.set_title(row['Model'], fontdict=title_font, pad=20)

fig.suptitle('LLM-as-a-Judge', fontsize=28, fontweight='bold', y=0.96)

plt.savefig('radar_chart_corrected.png', dpi=300, bbox_inches='tight')
plt.show()


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from math import pi

# Data setup
data = {
    'Model': ['deepseek-3.1', 'gpt5-mini', 'llama-4-scout'],
    'avg_accuracy': [1.57, 1.73, 1.37],
    'avg_independence': [1.77, 1.77, 1.43],
    'avg_granularity': [1.67, 1.87, 1.37],
    'avg_relevancy': [1.73, 1.9, 1.27]
}

df = pd.DataFrame(data)

# Define categories and their order
categories = ['Accuracy', 'Independence', 'Granularity', 'Relevancy']
N = len(categories)

# Compute angle for each axis
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1] # Close the loop

# Colors mapping
model_colors = {
    'deepseek-3.1': '#E6B875',
    'gpt5-mini': '#99DDC8',
    'llama-4-scout': '#86C9D6'
}

# Create figure - Increased width and height slightly to allow more spacing
fig, axs = plt.subplots(1, 3, figsize=(24, 8), subplot_kw=dict(polar=True))

# Adjust spacing significantly to prevent overlap
# wspace=0.6 should give enough room between the charts
plt.subplots_adjust(wspace=0.6, top=0.8) 

# Fonts
title_font = {'weight': 'bold', 'size': 20}
label_font = {'weight': 'bold', 'size': 14}

for i, (index, row) in enumerate(df.iterrows()):
    ax = axs[i]
    
    # Get values
    values = [row['avg_accuracy'], row['avg_independence'], row['avg_granularity'], row['avg_relevancy']]
    values += values[:1]
    
    # Plot
    model_name = row['Model']
    color = model_colors.get(model_name, '#86B8F5')
    
    ax.plot(angles, values, color=color, linewidth=2, linestyle='solid')
    ax.fill(angles, values, color=color, alpha=0.4)
    
    # Labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontdict=label_font)
    ax.tick_params(axis='x', pad=25) # Increased padding to move labels further out

    # Y-grids
    ax.set_yticks([0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels(['0.5', '1.0', '1.5', '2.0'], color='grey', size=10)
    ax.set_ylim(0, 2.05)
    
    # Grid styling
    ax.grid(color='lightgrey', linestyle='--')
    ax.spines['polar'].set_visible(False)
    ax.spines['polar'].set_color('lightgrey')

    # Title
    ax.set_title(model_name, fontdict=title_font, pad=30) # Increased pad

# Main Title
fig.suptitle('Human Blind Evaluation', fontsize=32, fontweight='bold', y=0.95)

plt.savefig('human_blind_evaluation_fixed.png', dpi=300, bbox_inches='tight')
plt.show()