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

    # FORCE 0 at bottom of colorbar
    vmin = 0.0
    vmax = float(np.nanmax(z))

    rows, cols = z.shape
    fig_w = 4.0
    fig_h = fig_w * rows / cols

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)

    height_scale = 1e9  # m → nm

    extent = [0, width_um, height_um, 0]
    show_axes = True

    im = ax.imshow(
        z * height_scale,
        cmap=cmap,
        vmin=vmin * height_scale,
        vmax=vmax * height_scale,
        interpolation="nearest",
        aspect="equal",
        origin="upper",
        extent=extent,
    )

    if title:
        ax.set_title(title, pad=6)

    if show_axes:
        ax.set_xlabel("X (µm)")
        ax.yaxis.set_visible(False)
    else:
        ax.set_axis_off()

    if show_colorbar:
        # EXACT same height as the image axis
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3.5%", pad=0.08)
        cbar = plt.colorbar(im, cax=cax)

        cbar.set_label(colorbar_label, rotation=90, labelpad=10)

        # More graduations
        cbar.locator = MaxNLocator(nbins=6)
        cbar.update_ticks()

        # Clean labels: no scientific offset, no trailing .00
        cbar.ax.yaxis.get_offset_text().set_visible(False)
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(clean_formatter))

    fig.tight_layout(pad=0.3)
    out_path = Path(out_path).with_suffix("." + file_ext)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return out_path


# --- batch folder render (no 'shape' arg anywhere) ---
def render_folder(in_dir, out_dir, cmap="magma"):
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for txt_file in sorted(in_dir.glob("*.txt")):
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
        raise SystemExit("Usage: python AFM_ASCII_Height_Map_Renderer.py <txt_folder>")

    txt_dir = Path(sys.argv[1]).resolve()
    base = "renders"
    i = 0
    while True:
        if i == 0:
            out_dir = txt_dir / base
        else:
            out_dir = txt_dir / f"{base}_{i}"
        if not out_dir.exists():
            break
        i += 1
    outs = render_folder(txt_dir, out_dir, cmap="magma")
    print(f"Rendered {len(outs)} files -> {out_dir}")
