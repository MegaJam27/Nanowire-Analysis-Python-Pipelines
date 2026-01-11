# --- imports (add/keep these at the top) ---
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import MaxNLocator, FuncFormatter


# --- AFM ASCII loader (variable rows OK, fixed columns) ---
def load_ascii_height_map(path):
    """
    Load AFM ASCII height map (.txt) with flexible resolution.
    """
    data = np.loadtxt(path)

    if data.ndim != 2:
        raise ValueError(f"{path}: expected 2D array, got {data.ndim}D")

    return data.astype(float, copy=False)


# --- clean tick formatter: 50 not 50.00; keeps decimals only when needed ---
def clean_formatter(x, pos):
    if abs(x) < 1e-12:
        return "0"
    if float(x).is_integer():
        return f"{int(x)}"
    return f"{x:g}"


# --- renderer: exact pixel display, colorbar same height as image, 0 at bottom, more ticks ---
def render_height_map(z, out_path, cmap="magma", dpi=300, file_ext="png",
                      show_axes=False, show_colorbar=True,
                      colorbar_label="Height (nm)", title=None,
                      expected_cols=512, width_um=2, height_um=2/3):
    # ensure expected orientation (optional safety)
    if z.shape[1] != expected_cols and z.shape[0] == expected_cols:
        z = z.T

    # Parse dimensions from filename if present
    import re
    dim_re = re.compile(r'_(\d+\.\d+)x(\d+\.\d+)um$')
    match = dim_re.search(str(out_path))
    if match:
        width_um = float(match.group(1))
        height_um = float(match.group(2))

    # Level the lowest height value to 0
    z = z - np.nanmin(z)

    # Rotate 90 degrees counterclockwise
    z = np.rot90(z, k=1)

    # FORCE 0 at bottom of colorbar
    vmin = 0.0
    vmax = float(np.nanmax(z))

    rows, cols = z.shape
    fig_w = 5.5
    fig_h = (fig_w /2) * rows / cols

    # Set larger font sizes for readability
    plt.rcParams.update({
        'font.size': 24,
        'axes.labelsize': 28,
        'xtick.labelsize': 28,
        'ytick.labelsize': 28,
    })

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    
    # Set fixed subplot position to keep render size consistent
    # [left, bottom, width, height] in figure coordinates (0-1)
    # Leave extra space on right (0.05 right margin) for colorbar labels
    ax.set_position([0.28, 0.14, 0.5 , 0.8])  # Fixed position with right margin

    height_scale = 1e9  # m → nm

    # After rotation, swap width and height in extent
    # Convert to nm for x-axis
    extent = [0, height_um * 1000, width_um * 1000, 0]  # height in nm, width still in µm
    show_axes = True

    im = ax.imshow(
        z * height_scale,
        cmap=cmap,
        vmin=vmin * height_scale,
        vmax=vmax * height_scale,
        interpolation="nearest",
        aspect="auto",  # Changed from equal to allow different scales
        origin="upper",
        extent=extent,
    )

    if title:
        ax.set_title(title, pad=6)

    if show_axes:
        # Place X-axis label on the left (vertical axis after rotation) - now in nm
        ax.set_ylabel("X (nm)")
        ax.xaxis.set_visible(False)
    else:
        ax.set_axis_off()

    if show_colorbar:
        # Colorbar at bottom, horizontal orientation
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("bottom", size="5%", pad=0.15)
        cbar = plt.colorbar(im, cax=cax, orientation='horizontal')

        cbar.set_label(colorbar_label, labelpad=8)

        # Set 4 ticks: 0 and 3 evenly spaced values up to max
        max_val = vmax * height_scale
        # Always round max to nearest 0.1
        nice_max = np.ceil(max_val * 10) / 10
        
        # Create intermediate values and round them nicely
        # Determine rounding increment based on max value
        if nice_max > 100:
            round_to = 10  # round to nearest 10
        elif nice_max > 10:
            round_to = 5   # round to nearest 5
        else:
            round_to = 1   # round to nearest 1
        
        tick1 = np.ceil((nice_max / 3) / round_to) * round_to
        tick2 = np.ceil((2 * nice_max / 3) / round_to) * round_to
        
        # Create 4 ticks: 0 and 3 intermediate values
        tick_values = [0, tick1, tick2, nice_max]
        cbar.set_ticks(tick_values)
        
        # Adjust tick label alignment so max value doesn't clash
        cbar.ax.tick_params(axis='x', which='major', pad=5)
        
        # Clean labels: no scientific offset, no trailing .00
        cbar.ax.xaxis.get_offset_text().set_visible(False)
        cbar.ax.xaxis.set_major_formatter(FuncFormatter(clean_formatter))
        
        # Pad max value label to consistent width (assume max format xxx.x = 5 chars)
        labels = cbar.ax.get_xticklabels()
        if len(labels) == 4:
            labels[-1].set_horizontalalignment('left')
            # Get the text and pad with spaces to ensure consistent width
            max_text = labels[-1].get_text()
            # Pad to 5 characters (xxx.x format) using non-breaking spaces for consistent width
            padded_text = max_text.ljust(5, '\u2009')  # thin space for padding
            labels[-1].set_text(padded_text)

    # Don't use tight_layout or bbox_inches since we have fixed positions
    # This keeps overall image dimensions constant
    out_path = Path(out_path).with_suffix("." + file_ext)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


# --- batch folder render (no 'shape' arg anywhere) ---
def render_folder(in_dir, out_dir, cmap="magma", image_dir=None):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # If image_dir is provided, get list of image stems (names without extension)
    allowed_stems = None
    if image_dir is not None:
        image_dir = Path(image_dir)
        if image_dir.exists():
            # Common image extensions
            image_exts = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp', '*.gif']
            allowed_stems = set()
            import re
            for ext in image_exts:
                for img in image_dir.glob(ext):
                    # Extract prefix before pattern like "_0.6000x0" or similar
                    # Match everything up to underscore followed by number.number pattern
                    match = re.match(r'^(.+?)_\d+\.\d+', img.stem)
                    if match:
                        allowed_stems.add(match.group(1))
                    else:
                        allowed_stems.add(img.stem)
            print(f"Found {len(allowed_stems)} image(s) in {image_dir}")
        else:
            print(f"Warning: image directory '{image_dir}' does not exist, processing all txt files")

    outputs = []
    import re
    for txt_file in sorted(in_dir.glob("*.txt")):
        # Extract prefix from txt filename (e.g., "100_nm_5_um_1" from "100_nm_5_um_1_0.6000x0.1969um.txt")
        txt_match = re.match(r'^(.+?)_\d+\.\d+', txt_file.stem)
        txt_prefix = txt_match.group(1) if txt_match else txt_file.stem
        
        # Skip if filtering is enabled and this file doesn't match
        if allowed_stems is not None and txt_prefix not in allowed_stems:
            continue
        
        z = load_ascii_height_map(txt_file)
        out = render_height_map(
            z,
            out_dir / txt_file.stem,
            cmap=cmap,
        )
        outputs.append(out)

    return outputs


# --- CLI entrypoint: python AFM_ASCII_Height_Map_Renderer.py txt_export ---
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python AFM_ASCII_Height_Map_Renderer.py <txt_folder> [image_folder]")

    txt_dir = Path(sys.argv[1]).resolve()
    image_dir = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    
    base = "renders_vertical"
    i = 0
    while True:
        if i == 0:
            out_dir = txt_dir / base
        else:
            out_dir = txt_dir / f"{base}_{i}"
        if not out_dir.exists():
            break
        i += 1
    outs = render_folder(txt_dir, out_dir, cmap="magma", image_dir=image_dir)
    print(f"Rendered {len(outs)} files -> {out_dir}")
