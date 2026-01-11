import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FuncFormatter

# =========================
# CONFIGURATION
# =========================

# Folder → width mapping (nm)
WIDTH_MAP = {
    "7349": 100,
    "7343_Middle_150nm": 150,
    "7343": 200,
    "7348": 500,
    "7371": 600,
}

# Filename pattern: 5_µm_P1.csv
FILENAME_RE = re.compile(r"(?P<pitch>\d+(?:\.\d+)?)_µm_P(?P<idx>\d+)\.csv")

DPI = 300
FIG_WIDTH_IN = 4.5


# =========================
# CSV PROFILE LOADER
# =========================*

def clean_axis_formatter(x, pos):
    if abs(x) < 1e-12:
        return "0"
    if float(x).is_integer():
        return f"{int(x)}"
    return f"{x:g}"

def load_first_profile(csv_path):
    """
    Load the first valid AFM profile curve from a Gwyddion-style CSV.

    Handles:
    - semicolon delimiter
    - header row
    - trailing ';'
    - empty profile columns
    - NaN rows inside profiles
    """
    data = np.genfromtxt(
        csv_path,
        delimiter=";",
        skip_header=1
    )

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"{csv_path}: unexpected CSV format")

    # Remove trailing empty column (due to final ';')
    if np.isnan(data[:, -1]).all():
        data = data[:, :-1]

    x_all = data[:, 0]

    # Find first profile with ANY valid data
    for col in range(1, data.shape[1]):
        y_all = data[:, col]

        valid = np.isfinite(x_all) & np.isfinite(y_all)
        if np.count_nonzero(valid) > 1:
            x = x_all[valid]
            y = y_all[valid]
            return x, y

    raise ValueError(f"{csv_path}: no valid profile data found")

# =========================
# AXIS OPTIONS
# =========================

FIX_X_RANGE = True          # Set False to disable
X_RANGE_NM = (-1000, 1000)    # nm (min, max)

FIX_Y_RANGE = True          # enable / disable
Y_RANGE_NM = (0, 200.0)  # nm (min, max)

# =========================
# CLEAN PROFILE RENDER
# =========================

def render_profile(x_um, y_nm, out_path, title=None):
    fig_height = FIG_WIDTH_IN * 0.4

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, fig_height), dpi=DPI)

    # ---- UNIT CONVERSION (DISPLAY ONLY) ----
    x_plot = x_um * 1e9   # m → nm
    y_plot = y_nm * 1e9   # m → nm

    ax.plot(x_plot, y_plot, color="black", linewidth=1.2)

    ax.set_xlabel("Position (nm)")
    ax.set_ylabel("Height (nm)")

    if title:
        ax.set_title(title, pad=6)

    ax.grid(False)

    # ---- OPTIONAL FIXED AXIS RANGES ----
    if FIX_X_RANGE:
        ax.set_xlim(X_RANGE_NM)

    if FIX_Y_RANGE:
        ax.set_ylim(Y_RANGE_NM)

    # ---- CLEAN AXES (NO SCIENTIFIC NOTATION) ----
    ax.xaxis.set_major_formatter(FuncFormatter(clean_axis_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(clean_axis_formatter))
    ax.xaxis.get_offset_text().set_visible(False)
    ax.yaxis.get_offset_text().set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    
# =========================
# MAIN PROCESSING LOGIC
# =========================

def process_root_folder(root_dir):
    root_dir = Path(root_dir).resolve()
    output_dir = root_dir / "renders"
    output_dir.mkdir(exist_ok=True)

    rendered = 0

    for sub in root_dir.iterdir():
        if not sub.is_dir():
            continue

        if sub.name not in WIDTH_MAP:
            continue  # skip unknown folders

        width_nm = WIDTH_MAP[sub.name]

        for csv_file in sub.glob("*.csv"):
            match = FILENAME_RE.fullmatch(csv_file.name)
            if not match:
                continue

            pitch = match.group("pitch")
            idx = match.group("idx")

            try:
                x_um, y_nm = load_first_profile(csv_file)
            except Exception as e:
                print(f"Skipping {csv_file.name}: {e}")
                continue

            out_name = f"{width_nm}_nm_{pitch}_µm_{idx}.png"
            out_path = output_dir / out_name

            render_profile(
                x_um,
                y_nm,
                out_path,
                title=None
            )

            rendered += 1

    print(f"Rendered {rendered} profile plots → {output_dir}")


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage:\n"
            "  python render_profiles.py <root_folder>"
        )

    process_root_folder(sys.argv[1])
