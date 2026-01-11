# -*- coding: utf-8 -*-

import os
import re
import codecs
import gwy

INPUT_ROOT = r"D:\Users\thoma\EPFL\Master\MA3\Semester_Project_LMSC\Measures\AFM\Processed"
OUTPUT_DIR = r"D:\Users\thoma\EPFL\Master\MA3\Semester_Project_LMSC\Measures\AFM\txt_export_new"

WIDTH_MAP = {
    "7349": 100,
    "7343": 200,
    "7348": 500,
    "7371": 600,
}

# Robust regex: ignores µ encoding
FNAME_RE = re.compile(r"(?P<pitch>\d+)_.*m_(?P<idx>\d+)\.gwy$", re.IGNORECASE)

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

for root, dirs, files in os.walk(INPUT_ROOT):

    folder_name = os.path.basename(root)
    if folder_name not in WIDTH_MAP:
        continue

    width_nm = WIDTH_MAP[folder_name]

    for fname in files:

        if not fname.lower().endswith(".gwy"):
            continue

        m = FNAME_RE.match(fname)
        if not m:
            print("Skipping (filename not understood):", fname)
            continue

        pitch = m.group("pitch")
        idx = m.group("idx")

        # Windows-safe Unicode paths
        in_path = os.path.join(root, fname).decode('mbcs')

        try:
            container = gwy.gwy_file_load(in_path)
        except Exception as e:
            print("Failed to load:", fname, e)
            continue

        # Register container and select data channel
        gwy.gwy_app_data_browser_add(container)

        data_ids = gwy.gwy_app_data_browser_get_data_ids(container)
        if not data_ids:
            print("No data channel in:", fname)
            continue

        print("data_ids:", data_ids)

        gwy.gwy_app_data_browser_select_data_field(container, data_ids[0])

        # Get data field for metadata
        key = "/{}/data".format(data_ids[0])
        data_field = container[key]
        xres = data_field.get_xres()
        yres = data_field.get_yres()
        xreal = data_field.get_xreal() * 1e6  # to um
        yreal = data_field.get_yreal() * 1e6  # to um

        out_name = "%d_nm_%s_um_%s_%.4fx%.4fum.txt" % (width_nm, pitch, idx, xreal, yreal)
        out_path_str = os.path.join(OUTPUT_DIR, out_name)
        out_path = out_path_str.encode('utf-8').decode('mbcs')

        # ---- ASCII export (extension selects exporter) ----
        try:
            gwy.gwy_file_save(container, out_path, gwy.RUN_NONINTERACTIVE)
        except Exception as e:
            print("Failed to export:", fname, e)
            continue

        # Add metadata header to the exported txt file
        with codecs.open(out_path, 'r', 'latin1') as f:
            content = f.read()
        header = ("# X resolution: {} pixels\n"
                  "# Y resolution: {} pixels\n"
                  "# X real: {:.4f} um\n"
                  "# Y real: {:.4f} um\n").format(xres, yres, xreal, yreal)
        with codecs.open(out_path, 'w', 'latin1') as f:
            f.write(header + content)

        print("Exported:", fname, "→", out_name)

print("Batch ASCII export completed.")
