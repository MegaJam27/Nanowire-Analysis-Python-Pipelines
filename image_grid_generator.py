#!/usr/bin/env python3
"""
Generate a grid figure from images organized by width and pitch parameters.
"""

import os
import argparse
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
from skimage.transform import resize
from typing import List, Tuple, Dict


def parse_filename(filename: str) -> Tuple[float, float]:
    """
    Extract width and pitch values from filename.
    Expected formats: 
    - {width}_nm_{pitch}_um_* (e.g., 100_nm_5_um_1_0.6000x0.png)
    - {width}_nm_{pitch}_µm_* (e.g., 100_nm_5_µm_2.png)
    where width is in nm and pitch is in µm
    
    Returns:
        Tuple of (width, pitch) or (None, None) if not found
    """
    # Match pattern: {number}_nm_{number}_um or {number}_nm_{number}_µm
    match = re.match(r'(\d+\.?\d*)_nm_(\d+\.?\d*)_(?:um|µm)', filename, re.IGNORECASE)
    
    if match:
        width = float(match.group(1))  # in nm
        pitch = float(match.group(2))  # in µm
        return width, pitch
    
    return None, None


def collect_images(input_folder: str, widths: List[float], pitches: List[float]) -> Dict[Tuple[float, float], str]:
    """
    Collect images from input folder that match the specified widths and pitches.
    
    Returns:
        Dictionary mapping (width, pitch) tuples to image file paths
    """
    image_map = {}
    
    # Common image extensions
    extensions = ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']
    
    for filename in os.listdir(input_folder):
        file_path = os.path.join(input_folder, filename)
        
        # Check if it's a file and has an image extension
        if not os.path.isfile(file_path):
            continue
        
        if not any(filename.lower().endswith(ext) for ext in extensions):
            continue
        
        # Parse width and pitch from filename
        width, pitch = parse_filename(filename)
        
        if width is None or pitch is None:
            continue
        
        # Check if this image matches our criteria
        if width in widths and pitch in pitches:
            image_map[(width, pitch)] = file_path
    
    return image_map


def create_grid_figure(image_map: Dict[Tuple[float, float], str], 
                      widths: List[float], 
                      pitches: List[float],
                      output_file: str = None,
                      figsize: Tuple[int, int] = None,
                      crop_to_average: bool = True):
    """
    Create a grid figure with images arranged by width (columns) and pitch (rows).
    If crop_to_average is True, images are center-cropped to average dimensions.
    If False, images are resized to average dimensions.
    """
    # Sort widths and pitches for consistent ordering
    widths = sorted(widths)
    pitches = sorted(pitches)
    
    n_rows = len(pitches)
    n_cols = len(widths)
    
    # Add 1 to rows and cols for label row/column
    n_rows_plot = n_rows + 1
    n_cols_plot = n_cols + 1
    
    # Calculate average dimensions across all images
    heights = []
    widths_px = []
    for image_path in image_map.values():
        if os.path.exists(image_path):
            img = mpimg.imread(image_path)
            heights.append(img.shape[0])
            widths_px.append(img.shape[1])
    
    if not heights:
        print("No valid images found!")
        return
    
    avg_height = int(np.mean(heights))
    avg_width = int(np.mean(widths_px))
    print(f"Average image dimensions: {avg_width}x{avg_height} pixels")
    if crop_to_average:
        print("Mode: Center crop to average size")
    else:
        print("Mode: Resize to average size")
    
    # Calculate figure size based on image aspect ratio
    if figsize is None:
        # Base size on actual image dimensions to avoid excess space
        img_aspect = avg_width / avg_height
        cell_height = 3.5  # inches per image cell
        cell_width = cell_height * img_aspect
        figsize = (n_cols * cell_width + 0.8, n_rows * cell_height + 0.5)
    
    fig = plt.figure(figsize=figsize)
    
    # Create gridspec with label row/column much narrower
    # All image columns have same width ratio now
    width_ratios = [0.6] + [1] * n_cols
    height_ratios = [0.15] + [1] * n_rows
    
    gs = gridspec.GridSpec(n_rows_plot, n_cols_plot, 
                          figure=fig,
                          width_ratios=width_ratios,
                          height_ratios=height_ratios,
                          left=0.01, right=0.99, top=0.98, bottom=0.02,
                          wspace=0.03, hspace=0.03)
    
    # Calculate font size based on figure dimensions for consistent legibility
    # Scale with both figure dimensions, with emphasis on height
    base_font_size = min(figsize[0], figsize[1]) * 1.6
    font_size = max(10, int(base_font_size))  # Minimum 10pt for readability
    
    # Top-left corner: Pitch\ Width label
    ax_corner = fig.add_subplot(gs[0, 0])
    ax_corner.text(0.5, 0.5, 'Pitch \\ Width', 
                   ha='center', va='center', 
                   transform=ax_corner.transAxes,
                   fontsize=font_size, fontweight='bold')
    ax_corner.axis('off')
    
    # Top row: Width labels (column headers)
    for j, width in enumerate(widths):
        ax_header = fig.add_subplot(gs[0, j + 1])
        ax_header.text(0.5, 0.5, f'{int(width) if width == int(width) else width} nm',
                      ha='center', va='center',
                      transform=ax_header.transAxes,
                      fontsize=font_size, fontweight='bold')
        ax_header.axis('off')
    
    # Left column: Pitch labels (row headers)
    for i, pitch in enumerate(pitches):
        ax_row_label = fig.add_subplot(gs[i + 1, 0])
        ax_row_label.text(0.5, 0.5, f'{int(pitch) if pitch == int(pitch) else pitch} µm',
                         ha='center', va='center',
                         transform=ax_row_label.transAxes,
                         fontsize=font_size, fontweight='bold', rotation=0)
        ax_row_label.axis('off')
    
    # Populate the grid
    for i, pitch in enumerate(pitches):
        for j, width in enumerate(widths):
            ax = fig.add_subplot(gs[i + 1, j + 1])
            
            # Get the image path for this combination
            image_path = image_map.get((width, pitch))
            
            if image_path and os.path.exists(image_path):
                img = mpimg.imread(image_path)
                
                if crop_to_average:
                    # Center crop to average dimensions
                    h, w = img.shape[:2]
                    
                    # Calculate crop region (centered)
                    start_y = max(0, (h - avg_height) // 2)
                    start_x = max(0, (w - avg_width) // 2)
                    end_y = min(h, start_y + avg_height)
                    end_x = min(w, start_x + avg_width)
                    
                    # Crop the image
                    img = img[start_y:end_y, start_x:end_x]
                else:
                    # Resize to average dimensions
                    img = resize(img, (avg_height, avg_width), preserve_range=True, anti_aliasing=True)
                    if img.dtype != np.uint8 and img.max() <= 1.0:
                        pass  # Already in 0-1 range
                    elif img.max() > 1.0:
                        img = img / 255.0  # Convert to 0-1 range
                
                ax.imshow(img, aspect='equal')
                ax.set_aspect('equal', adjustable='box')
                ax.axis('off')
            else:
                # No image found for this combination
                ax.text(0.5, 0.5, 'No image', 
                       ha='center', va='center', 
                       transform=ax.transAxes)
                ax.axis('off')
    
    if output_file:
        # Save with fixed aspect ratio - don't use bbox_inches='tight' to preserve exact dimensions
        fig.savefig(output_file, dpi=300, pad_inches=0.05)
        print(f"Figure saved to: {output_file}")
        plt.close(fig)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Generate a grid figure from images organized by width and pitch parameters.'
    )
    parser.add_argument('input_folder', type=str, 
                       help='Path to folder containing images')
    parser.add_argument('--widths', type=float, nargs='+', required=True,
                       help='List of width values to include (e.g., --widths 100 200 300)')
    parser.add_argument('--pitches', type=float, nargs='+', required=True,
                       help='List of pitch values to include (e.g., --pitches 50 100 150)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file path (optional, defaults to grid_figure.png in input folder)')
    parser.add_argument('--figsize', type=float, nargs=2, default=None,
                       help='Figure size as width height in inches (e.g., --figsize 12 8)')
    parser.add_argument('--no-crop', action='store_true',
                       help='Resize images to average size instead of cropping them')
    
    args = parser.parse_args()
    
    # Validate input folder
    if not os.path.isdir(args.input_folder):
        print(f"Error: Input folder '{args.input_folder}' does not exist.")
        return
    
    # Default output to input folder if not specified
    if args.output is None:
        args.output = os.path.join(args.input_folder, 'grid_figure.png')
    else:
        # If output is specified but is just a filename, put it in input folder
        if not os.path.dirname(args.output):
            args.output = os.path.join(args.input_folder, args.output)
    
    # Collect images
    print(f"Scanning folder: {args.input_folder}")
    print(f"Looking for widths: {args.widths}")
    print(f"Looking for pitches: {args.pitches}")
    
    image_map = collect_images(args.input_folder, args.widths, args.pitches)
    
    print(f"\nFound {len(image_map)} images matching criteria:")
    for (width, pitch), path in sorted(image_map.items()):
        print(f"  Width={width}, Pitch={pitch}: {os.path.basename(path)}")
    
    if not image_map:
        print("\nNo images found matching the specified criteria.")
        print("Please check that image filenames contain 'width' and 'pitch' values.")
        return
    
    # Create the figure
    print("\nGenerating figure...")
    create_grid_figure(image_map, args.widths, args.pitches, 
                      output_file=args.output, 
                      figsize=tuple(args.figsize) if args.figsize else None,
                      crop_to_average=not args.no_crop)


if __name__ == '__main__':
    main()
