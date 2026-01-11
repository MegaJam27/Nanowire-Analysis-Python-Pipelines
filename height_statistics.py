import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# ================== USER PARAMETERS ==================
TOP_PERCENT = 20  # keep top 20% heights
HEIGHT_UNIT_CONVERSION = 1.0 * 1e9  # assume nm already
# =====================================================

def load_ascii_height_map(path):
    data = []
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            try:
                data.extend([float(x) for x in line.split()])
            except ValueError:
                continue
    return np.array(data)

def extract_metadata(filename):
    """
    Expected format:
    500_nm_5_µm_1.txt
    """
    m = re.match(r"(\d+)_nm_(\d+)_um_\d+", filename)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))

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

def analyze_folder(root):
    pooled = defaultdict(list)

    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if not fn.lower().endswith(".txt"):
                continue

            meta = extract_metadata(fn)
            if meta is None:
                continue

            width, pitch = meta
            path = os.path.join(dirpath, fn)

            heights = load_ascii_height_map(path)
            heights = heights * HEIGHT_UNIT_CONVERSION
            heights = heights[np.isfinite(heights)]
            
            # Level to 0 by subtracting minimum
            if len(heights) > 0:
                heights = heights - np.min(heights)
            
            heights = heights[heights != 0]

            if len(heights) == 0:
                continue

            cutoff = np.percentile(heights, 100 - TOP_PERCENT)
            heights = heights[heights >= cutoff]

            pooled[(width, pitch)].extend(heights.tolist())

    rows = []

    for (width, pitch), values in pooled.items():
        values = np.array(values)

        median = np.median(values)
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        rq = np.sqrt(np.mean((values - np.mean(values)) ** 2))

        rows.append({
            "Width (nm)": width,
            "Pitch (µm)": pitch,
            "Median height (nm)": median,
            "IQR (nm)": iqr,
            "IQR/2 (nm)": iqr / 2,
            "Rq (nm)": rq,
            "N points": len(values)
        })

    return pd.DataFrame(rows)

def plot_bar(df, outdir):
    widths = sorted(df["Width (nm)"].unique())
    pitches = sorted(df["Pitch (µm)"].unique())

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
    #colors = ['#2596be', '#66c2a5', '#abdda4', '#e6f598', '#ffffbf', '#fee08b', '#fdae61', '#f46d43', '#d53e4f']
    colors = ["#63c956", "#f7f76b", '#fdae61', '#d53e4f']

    for i, pitch in enumerate(pitches):
        subset = df[df["Pitch (µm)"] == pitch]
        subset = subset.set_index("Width (nm)").reindex(widths)

        # Center bars on each width value
        offset = (i - (len(pitches) - 1) / 2) * bar_width
        x = np.arange(len(widths)) + offset
        # Use specified colors
        color = colors[i % len(colors)]
        ax.bar(
            x,
            subset["Median height (nm)"],
            yerr=subset["IQR/2 (nm)"],
            capsize=4,
            width=bar_width,
            color=color,
            label=f"{pitch} µm",
            error_kw={'linewidth': 1.5}
        )

    ax.set_xticks(np.arange(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_xlabel("Nominal Width (nm)")
    ax.set_ylabel("Median height (nm)")
    ax.legend(title="Pitch", loc='upper right')
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.ticklabel_format(useOffset=False, style='plain', axis='y')

    plt.tight_layout()
    png_path = get_incremented_path(os.path.join(outdir, "height_vs_pitch.png"))
    plt.savefig(png_path, dpi=600)
    plt.close()

def main(sample_folder):
    results = os.path.join(sample_folder, "Results")
    os.makedirs(results, exist_ok=True)

    df = analyze_folder(sample_folder)
    if df.empty:
        print("No valid height maps found. Check filename format and folder.")
        print("Expected format: <width>_nm_<pitch>_µm_<index>.txt")
        return

    df.sort_values(["Width (nm)", "Pitch (µm)"], inplace=True)

    excel_path = get_incremented_path(os.path.join(results, "summary.xlsx"))
    df.to_excel(excel_path, index=False)

    plot_bar(df, results)

    print(f"Results written to: {results}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python summarize_heights.py <sample_folder>")
        sys.exit(1)

    main(sys.argv[1])
