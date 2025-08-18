import graph_util
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text


def plot_performance_with_labels(df, ylabel='% Bits Correct', title=None):
    fig, ax = plt.subplots(figsize=(6, 4))  # Or use set_size()

    # Plot lines for each model
    for col in df.columns:
        ax.plot(df.index, df[col], marker='.', label=col)

    texts = []
    # Annotate only min and max at each length
    for x_val in df.index:
        y_values = df.loc[x_val]
        if y_values.isnull().all():
            continue  # skip if no data at this x

        max_idx = y_values.idxmax()
        min_idx = y_values.idxmin()

        y_max = y_values[max_idx]
        y_min = y_values[min_idx]

        if pd.notna(y_max):
            texts.append(ax.text(x_val, y_max + 1.5, f'{y_max:.1f}\\%', fontsize=12, ha='center'))
        if pd.notna(y_min) and min_idx != max_idx:
            texts.append(ax.text(x_val, y_min - 3.5, f'{y_min:.1f}\\%', fontsize=12, ha='center'))

    # Format axes
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(50, 105)
    ax.set_xticks(df.index)
    ax.set_yticks(np.arange(50, 110, 10))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}\\%'))

    # Light grid
    ax.grid(True, which='major', axis='both', linestyle='--', linewidth=0.5, color='gray', alpha=0.3)

    # Aesthetics
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=12)
    if title:
        ax.set_title(title, fontsize=14)
    # Auto-adjust overlapping annotations
    #adjust_text(texts, ax=ax, expand_points=(1.2, 1.4), arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

    plt.xlabel('Length (Bits)',fontsize=12)  # Set x-axis label
    plt.ylabel(r'\% Bits Correct', fontsize=12)  # Set y-axis label

    plt.tight_layout()
    pdf_filename = 'performance_comparison.pdf'
    plt.savefig(pdf_filename, format='pdf', bbox_inches='tight')
    plt.show()




# Load CSV
df = pd.read_csv("general_performance_paper_plot.csv")

#df = df[df["length"]<=64]
# Ensure proper types
df["length"] = pd.to_numeric(df["length"])
df["percent_right"] = pd.to_numeric(df["percent_right"]) * 100  # Convert to %
# Pivot so that 'length' is the index, 'title' are columns, and 'percent_right' are values
pivoted = df.pivot(index="length", columns="title", values="percent_right")

# Call the plotting function
plot_performance_with_labels(pivoted)

