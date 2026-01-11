import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def get_incremented_path(base_path):
    """Get a unique file path by incrementing the name if it already exists."""
    if not os.path.exists(base_path):
        return base_path
    
    base_dir = os.path.dirname(base_path)
    base_name = os.path.basename(base_path)
    name, ext = os.path.splitext(base_name)
    
    i = 1
    while True:
        new_path = os.path.join(base_dir, f"{name}_{i}{ext}")
        if not os.path.exists(new_path):
            return new_path
        i += 1

def plot_fwhm(df, output_dir):
    """Create bar plot for FWHM grouped by pitch."""
    widths = sorted(df['Width'].unique())
    sizes = sorted(df['Size (µm)'].unique())
    
    # Optimized for two-column article format
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'legend.title_fontsize': 11,
        'lines.linewidth': 1.5,
        'lines.markersize': 6
    })
    
    fig, ax = plt.subplots(figsize=(5, 4))
    bar_width = 0.15
    colors = ["#63c956", "#f7f76b", '#fdae61', '#d53e4f']
    
    for i, size in enumerate(sizes):
        subset = df[df['Size (µm)'] == size].set_index('Width').reindex(widths)
        offset = (i - (len(sizes) - 1) / 2) * bar_width
        x = np.arange(len(widths)) + offset
        
        color = colors[i % len(colors)]
        ax.bar(
            x,
            subset['FWHM mean'],
            yerr=subset['FWHM std'],
            capsize=4,
            width=bar_width,
            color=color,
            label=f'{size} µm',
            error_kw={'linewidth': 1.5}
        )
    
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_xlabel('Nominal Width')
    ax.set_ylabel('FWHM (nm)')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.ticklabel_format(useOffset=False, style='plain', axis='y')
    
    # Extend y-axis by 300 nm
    y_max = ax.get_ylim()[1]
    ax.set_ylim(bottom=0, top=y_max)
    
    plt.tight_layout()
    out_path = get_incremented_path(os.path.join(output_dir, 'FWHM_plot.png'))
    plt.savefig(out_path, dpi=600)
    plt.close()
    print(f"Saved FWHM plot: {out_path}")

def plot_peak_height(df, output_dir):
    """Create bar plot for Peak Height grouped by pitch."""
    widths = sorted(df['Width'].unique())
    sizes = sorted(df['Size (µm)'].unique())
    
    # Optimized for two-column article format
    plt.rcParams.update({
        'font.size': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'legend.title_fontsize': 11,
        'lines.linewidth': 1.5,
        'lines.markersize': 6
    })
    
    fig, ax = plt.subplots(figsize=(5, 4))
    bar_width = 0.15
    colors = ["#63c956", "#f7f76b", '#fdae61', '#d53e4f']
    
    for i, size in enumerate(sizes):
        subset = df[df['Size (µm)'] == size].set_index('Width').reindex(widths)
        offset = (i - (len(sizes) - 1) / 2) * bar_width
        x = np.arange(len(widths)) + offset
        
        color = colors[i % len(colors)]
        ax.bar(
            x,
            subset['Peak height mean'],
            yerr=subset['Peak height std'],
            capsize=4,
            width=bar_width,
            color=color,
            label=f'{size} µm',
            error_kw={'linewidth': 1.5}
        )
    
    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_xlabel('Nominal Width')
    ax.set_ylabel('Peak Height (nm)')
    ax.legend(title='Pitch', loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    ax.ticklabel_format(useOffset=False, style='plain', axis='y')
    
    plt.tight_layout()
    out_path = get_incremented_path(os.path.join(output_dir, 'Peak_Height_plot.png'))
    plt.savefig(out_path, dpi=600)
    plt.close()
    print(f"Saved Peak Height plot: {out_path}")

def main(results_file):
    """Main function to create plots from Results.xlsx"""
    if not os.path.exists(results_file):
        print(f"Error: {results_file} not found")
        return
    
    df = pd.read_excel(results_file)
    output_dir = os.path.dirname(results_file)
    
    plot_fwhm(df, output_dir)
    plot_peak_height(df, output_dir)
    
    print("Plots completed successfully!")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        # Try to find Results.xlsx in common locations
        possible_paths = [
            os.path.join(os.getcwd(), "Results", "Results.xlsx"),
            os.path.join(os.getcwd(), "Results.xlsx"),
            os.path.join(os.path.dirname(__file__), "Results", "Results.xlsx"),
            os.path.join(os.path.dirname(__file__), "Results.xlsx")
        ]
        results_file = None
        for path in possible_paths:
            if os.path.exists(path) and os.path.isfile(path):
                results_file = path
                break
        
        if results_file is None:
            print("Error: Results.xlsx not found. Please specify the path:")
            print("Usage: python plot_profiles.py <path_to_Results.xlsx>")
            print("\nSearched in:")
            for path in possible_paths:
                print(f"  - {path}")
            sys.exit(1)
    else:
        results_file = sys.argv[1]
        # If user provides a directory, look for Results.xlsx inside it
        if os.path.isdir(results_file):
            results_file = os.path.join(results_file, "Results.xlsx")
    
    main(results_file)
