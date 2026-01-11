"""
Nanowire Deposition Volume Analysis
Computes and plots the volume of nanowire deposited based on array geometry
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


class NanowireVolumeAnalyzer:
    """Analyzes nanowire deposition volumes for different array configurations"""
    
    def __init__(self):
        # Pitch to array dimension mapping (in micrometers)
        # Total array height = pitch * (number_of_wires + 1)
        self.pitch_to_array_dim = {
            5: 445,
            10: 440,
            20: 420,
            40: 400
        }
        
        # Mask layer parameters
        self.mask_thickness = 0.025  # 25 nm = 0.025 µm
        
        # Data storage
        self.height_data = None
        self.fwhm_data = None
        self.combined_data = None
        
    def load_height_data(self, excel_file_path):
        """
        Load wire height data from Median_Height.xlsx
        
        Expected columns:
        - Width (nm)
        - Pitch (µm)
        - Median height (nm)
        - IQR (nm), IQR/2 (nm), Rq (nm), N points
        
        Parameters:
        -----------
        excel_file_path : str
            Path to the Median_Height.xlsx file
        """
        try:
            df = pd.read_excel(excel_file_path)
            print(f"Loaded height data from {excel_file_path}")
            print(f"Columns found: {df.columns.tolist()}")
            print(f"Shape: {df.shape}")
            print("\nFirst few rows:")
            print(df.head())
            
            # Convert width from nm to µm
            if 'Width (nm)' in df.columns:
                df['width_um'] = df['Width (nm)'] / 1000
            
            # Convert height from nm to µm
            if 'Median height (nm)' in df.columns:
                df['height_um'] = df['Median height (nm)'] / 1000
            
            # Keep pitch as is (already in µm)
            if 'Pitch (µm)' in df.columns:
                df['pitch_um'] = df['Pitch (µm)']
            
            self.height_data = df
            return df
            
        except FileNotFoundError:
            print(f"Error: File {excel_file_path} not found")
            return None
        except Exception as e:
            print(f"Error loading Excel file: {e}")
            return None
    
    def load_fwhm_data(self, excel_file_path):
        """
        Load FWHM data from Profiles.xlsx
        
        Expected columns:
        - Width (as string like "100 nm")
        - Size (µm)
        - FWHM mean (nm)
        - FWHM std
        - Peak height mean, Peak height std, Profiles counted
        
        Parameters:
        -----------
        excel_file_path : str
            Path to the Profiles.xlsx file
        """
        try:
            df = pd.read_excel(excel_file_path)
            print(f"\nLoaded FWHM data from {excel_file_path}")
            print(f"Columns found: {df.columns.tolist()}")
            print(f"Shape: {df.shape}")
            print("\nFirst few rows:")
            print(df.head())
            
            # Convert FWHM from nm to µm
            if 'FWHM mean' in df.columns:
                df['fwhm_um'] = df['FWHM mean'] / 1000
            
            # Parse width from string format "100 nm" to numeric
            if 'Width' in df.columns:
                # Extract numeric value from strings like "100 nm", "200 nm"
                df['width_nm'] = df['Width'].str.extract(r'(\d+)').astype(float)
                df['width_um'] = df['width_nm'] / 1000
            
            # Keep pitch column if present (Size column)
            if 'Size (µm)' in df.columns:
                df['pitch_um'] = df['Size (µm)']
            
            self.fwhm_data = df
            return df
            
        except FileNotFoundError:
            print(f"Error: File {excel_file_path} not found")
            return None
        except Exception as e:
            print(f"Error loading Excel file: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def merge_data(self):
        """
        Merge height and FWHM data on Width and Pitch
        """
        if self.height_data is None or self.fwhm_data is None:
            print("Error: Both height and FWHM data must be loaded first")
            return None
        
        # Merge on width and pitch
        # Create a rounded width key for matching (handle floating point precision)
        height_df = self.height_data.copy()
        fwhm_df = self.fwhm_data.copy()
        
        # Create matching keys
        height_df['merge_key'] = height_df['width_um'].round(3).astype(str) + '_' + height_df['pitch_um'].astype(str)
        fwhm_df['merge_key'] = fwhm_df['width_um'].round(3).astype(str) + '_' + fwhm_df['pitch_um'].astype(str)
        
        # Merge on the key, including FWHM std for error bars
        merged = pd.merge(
            height_df, 
            fwhm_df[['merge_key', 'fwhm_um', 'FWHM std']], 
            on='merge_key', 
            how='left'
        )
        
        # Drop the merge key
        merged = merged.drop(columns=['merge_key'])
        
        # Convert IQR/2 from nm to µm for error propagation
        if 'IQR/2 (nm)' in merged.columns:
            merged['height_error_um'] = merged['IQR/2 (nm)'] / 1000
        
        # Convert FWHM std from nm to µm for width error
        if 'FWHM std' in merged.columns:
            merged['width_error_um'] = merged['FWHM std'] / 1000
        
        self.combined_data = merged
        print("\nMerged data:")
        print(merged[['width_um', 'pitch_um', 'height_um', 'fwhm_um']].head(10))
        
        return merged
    
    def compute_wire_volume(self, width, pitch, height):
        """
        Compute the volume of deposited material for a single wire
        
        Assumptions:
        - Square top cross-section (using median height)
        - Volume = width × height × length
        
        Parameters:
        -----------
        width : float
            Nominal wire width (µm)
        pitch : float
            Wire pitch (µm)
        height : float
            Wire height (µm)
        
        Returns:
        --------
        volume : float
            Single wire volume in µm³
        """
        # Get array dimension based on pitch
        array_dim = self.pitch_to_array_dim.get(pitch, None)
        
        if array_dim is None:
            print(f"Warning: No array dimension defined for pitch {pitch} µm")
            return None
        
        # Wire length equals array dimension (assuming square or rectangular arrays)
        wire_length = array_dim
        
        # Cross-sectional area (square top)
        cross_section_area = width * height
        
        # Wire volume (deposited material only)
        wire_volume = cross_section_area * wire_length
        
        return wire_volume
    
    def compute_mask_volume(self, width, pitch):
        """
        Compute the volume etched into the mask layer
        
        Mask volume = width × length × 25nm × number_of_wires
        
        Parameters:
        -----------
        width : float
            Nominal wire width (µm)
        pitch : float
            Wire pitch (µm)
        
        Returns:
        --------
        mask_volume : float
            Total mask volume in µm³
        """
        # Get array dimension
        array_dim = self.pitch_to_array_dim.get(pitch, None)
        
        if array_dim is None:
            return None
        
        # Calculate number of wires
        # Array dimension = pitch * (N + 1)
        num_wires = int(array_dim / pitch) - 1
        
        # Mask volume per wire
        mask_volume_per_wire = width * array_dim * self.mask_thickness
        
        # Total mask volume
        total_mask_volume = mask_volume_per_wire * num_wires
        
        return total_mask_volume, num_wires
    
    def compute_total_array_volume(self, width, pitch, height):
        """
        Compute total volume for entire array (all wires)
        
        Total volume = (wire_volume + mask_volume_per_wire) × number_of_wires
        
        Parameters:
        -----------
        width : float
            Nominal wire width (µm)
        pitch : float
            Wire pitch (µm)
        height : float
            Wire height (µm)
        
        Returns:
        --------
        total_volume : float
            Total array volume in µm³
        num_wires : int
            Number of wires in the array
        """
        # Single wire volume
        wire_volume = self.compute_wire_volume(width, pitch, height)
        
        if wire_volume is None:
            return None, None
        
        # Mask volume
        mask_result = self.compute_mask_volume(width, pitch)
        if mask_result is None:
            return None, None
        
        mask_volume_total, num_wires = mask_result
        mask_volume_per_wire = mask_volume_total / num_wires if num_wires > 0 else 0
        
        # Total volume for all wires
        total_volume = (wire_volume + mask_volume_per_wire) * num_wires
        
        return total_volume, num_wires
    
    def compute_all_volumes(self):
        """
        Compute volumes for all wires in the loaded dataset with error propagation
        
        Returns:
        --------
        results : DataFrame
            Original data with added volume columns and error bars
        """
        if self.combined_data is None or len(self.combined_data) == 0:
            print("Error: No combined data available. Run merge_data() first.")
            return None
        
        # Create a copy of the dataframe
        results = self.combined_data.copy()
        
        # Compute volumes for each configuration
        single_wire_volumes = []
        mask_volumes = []
        total_volumes = []
        num_wires_list = []
        single_wire_errors = []
        total_volume_errors = []
        
        for idx, row in results.iterrows():
            width = row.get('width_um', None)
            pitch = row.get('pitch_um', None)
            height = row.get('height_um', None)
            width_error = row.get('width_error_um', 0)
            height_error = row.get('height_error_um', 0)
            
            if None in [width, pitch, height]:
                print(f"Warning: Missing data in row {idx}")
                single_wire_volumes.append(None)
                mask_volumes.append(None)
                total_volumes.append(None)
                num_wires_list.append(None)
                single_wire_errors.append(None)
                total_volume_errors.append(None)
                continue
            
            # Get array dimension and number of wires
            array_dim = self.pitch_to_array_dim.get(pitch, None)
            if array_dim is None:
                single_wire_volumes.append(None)
                mask_volumes.append(None)
                total_volumes.append(None)
                num_wires_list.append(None)
                single_wire_errors.append(None)
                total_volume_errors.append(None)
                continue
            
            num_wires = int(array_dim / pitch) - 1
            wire_length = array_dim
            
            # Single wire volume (deposited material)
            wire_vol = self.compute_wire_volume(width, pitch, height)
            single_wire_volumes.append(wire_vol)
            
            # Error propagation for single wire volume: V = w × h × l
            # δV = sqrt((h×l×δw)² + (w×l×δh)² + (w×h×δl)²)
            # Assuming length uncertainty is negligible (δl ≈ 0)
            if wire_vol is not None and width_error > 0 and height_error > 0:
                dV_dw = height * wire_length
                dV_dh = width * wire_length
                wire_vol_error = np.sqrt((dV_dw * width_error)**2 + (dV_dh * height_error)**2)
                single_wire_errors.append(wire_vol_error)
            else:
                single_wire_errors.append(0)
            
            # Total array volume
            total_vol, _ = self.compute_total_array_volume(width, pitch, height)
            total_volumes.append(total_vol)
            num_wires_list.append(num_wires)
            
            # Error for total array volume (includes mask contribution)
            # Total = (wire_vol + mask_vol_per_wire) × num_wires
            if total_vol is not None and len(single_wire_errors) > 0:
                # Mask volume error is dominated by width uncertainty
                mask_vol_per_wire = width * wire_length * self.mask_thickness
                dMask_dw = wire_length * self.mask_thickness
                mask_error_per_wire = dMask_dw * width_error if width_error > 0 else 0
                
                # Combined error per wire
                combined_error_per_wire = np.sqrt(single_wire_errors[-1]**2 + mask_error_per_wire**2)
                
                # Total error for all wires
                total_vol_error = combined_error_per_wire * num_wires
                total_volume_errors.append(total_vol_error)
            else:
                total_volume_errors.append(0)
            
            # Mask volume
            mask_result = self.compute_mask_volume(width, pitch)
            mask_vol = mask_result[0] if mask_result else None
            mask_volumes.append(mask_vol)
        
        results['single_wire_volume_um3'] = single_wire_volumes
        results['single_wire_volume_error_um3'] = single_wire_errors
        results['mask_volume_um3'] = mask_volumes
        results['total_array_volume_um3'] = total_volumes
        results['total_array_volume_error_um3'] = total_volume_errors
        results['num_wires'] = num_wires_list
        
        return results
    
    def plot_volume_vs_width(self, results, output_dir=None, plot_type='all', exclude_widths=None):
        """
        Plot volume vs nominal width for different pitch values as bar plots
        
        Parameters:
        -----------
        results : DataFrame
            Results from compute_all_volumes()
        output_dir : str, optional
            Directory to save the figures
        plot_type : str, optional
            Which plot(s) to create: 'single', 'total', 'ratio', or 'all' (default: 'all')
        exclude_widths : list, optional
            List of widths (in nm) to exclude from plots. Example: [100, 200]
        """
        if results is None or len(results) == 0:
            print("Error: No results to plot")
            return
        
        # Filter out excluded widths if specified
        if exclude_widths is not None and len(exclude_widths) > 0:
            # Convert excluded widths from nm to µm for comparison
            exclude_widths_um = [w / 1000 for w in exclude_widths]
            results = results[~results['width_um'].isin(exclude_widths_um)].copy()
            print(f"Excluding widths: {exclude_widths} nm")
            
            if len(results) == 0:
                print("Error: No data remaining after exclusions")
                return
        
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
        
        # Get unique values
        widths = sorted(results['width_um'].unique())
        pitches = sorted(results['pitch_um'].unique())
        
        bar_width = 0.15
        colors = ["#63c956", "#f7f76b", '#fdae61', '#d53e4f']
        
        # Width labels in nm
        width_labels = [f"{int(w*1000)} nm" for w in widths]
        
        # === Plot 1: Single Wire Volume ===
        if plot_type in ['single', 'all']:
            fig, ax = plt.subplots(figsize=(5, 4))
        
        for i, pitch in enumerate(pitches):
            subset = results[results['pitch_um'] == pitch].set_index('width_um').reindex(widths)
            offset = (i - (len(pitches) - 1) / 2) * bar_width
            x = np.arange(len(widths)) + offset
            
            color = colors[i % len(colors)]
            ax.bar(
                x,
                subset['single_wire_volume_um3'],
                yerr=subset['single_wire_volume_error_um3'],
                capsize=4,
                width=bar_width,
                color=color,
                label=f'{int(pitch)} µm',
                error_kw={'linewidth': 1.5}
            )
        
            ax.set_xticks(np.arange(len(widths)))
            ax.set_xticklabels(width_labels)
            ax.set_xlabel('Nominal Width')
            ax.set_ylabel('Single Wire Volume (µm³)')
            ax.legend(title='Pitch', loc='upper right')
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            ax.ticklabel_format(useOffset=False, style='plain', axis='y')
            
            plt.tight_layout()
            
            if output_dir:
                out_path1 = Path(output_dir) / 'single_wire_volume.png'
                plt.savefig(out_path1, dpi=600, bbox_inches='tight')
                print(f"Figure saved to {out_path1}")
            
            plt.show()
        
        # === Plot 2: Total Array Volume ===
        if plot_type in ['total', 'all']:
            fig, ax = plt.subplots(figsize=(5, 4))
        
            for i, pitch in enumerate(pitches):
                subset = results[results['pitch_um'] == pitch].set_index('width_um').reindex(widths)
                offset = (i - (len(pitches) - 1) / 2) * bar_width
                x = np.arange(len(widths)) + offset
                
                color = colors[i % len(colors)]
                ax.bar(
                    x,
                    subset['total_array_volume_um3'],
                    yerr=subset['total_array_volume_error_um3'],
                    capsize=4,
                    width=bar_width,
                    color=color,
                    label=f'{int(pitch)} µm',
                    error_kw={'linewidth': 1.5}
                )
            
            ax.set_xticks(np.arange(len(widths)))
            ax.set_xticklabels(width_labels)
            ax.set_xlabel('Nominal Width')
            ax.set_ylabel('Total Array Volume (µm³)')
            ax.legend(title='Pitch', loc='upper right')
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            ax.ticklabel_format(useOffset=False, style='plain', axis='y')
            
            plt.tight_layout()
            
            if output_dir:
                out_path2 = Path(output_dir) / 'total_array_volume.png'
                plt.savefig(out_path2, dpi=600, bbox_inches='tight')
                print(f"Figure saved to {out_path2}")
            
            plt.show()
        
        # === Plot 3: Height over Volume Ratio ===
        if plot_type in ['ratio', 'all']:
            fig, ax = plt.subplots(figsize=(5, 4))
        
            # Compute height over volume ratio
            results_with_ratio = results.copy()
            results_with_ratio['height_over_volume'] = results_with_ratio['height_um'] / results_with_ratio['single_wire_volume_um3']
            
            # Error propagation for ratio: R = h/V
            # δR = sqrt((δh/V)² + (h*δV/V²)²)
            results_with_ratio['height_over_volume_error'] = np.sqrt(
                (results_with_ratio['height_error_um'] / results_with_ratio['single_wire_volume_um3'])**2 +
                (results_with_ratio['height_um'] * results_with_ratio['single_wire_volume_error_um3'] / 
                 results_with_ratio['single_wire_volume_um3']**2)**2
            )
            
            for i, pitch in enumerate(pitches):
                subset = results_with_ratio[results_with_ratio['pitch_um'] == pitch].set_index('width_um').reindex(widths)
                offset = (i - (len(pitches) - 1) / 2) * bar_width
                x = np.arange(len(widths)) + offset
                
                color = colors[i % len(colors)]
                ax.bar(
                    x,
                    subset['height_over_volume'],
                    yerr=subset['height_over_volume_error'],
                    capsize=4,
                    width=bar_width,
                    color=color,
                    label=f'{int(pitch)} µm',
                    error_kw={'linewidth': 1.5}
                )
            
            ax.set_xticks(np.arange(len(widths)))
            ax.set_xticklabels(width_labels)
            ax.set_xlabel('Nominal Width')
            ax.set_ylabel('Height/Volume (µm⁻²)')
            ax.legend(title='Pitch', loc='upper right')
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            ax.ticklabel_format(useOffset=False, style='plain', axis='y')
            
            plt.tight_layout()
            
            if output_dir:
                out_path3 = Path(output_dir) / 'height_over_volume_ratio.png'
                plt.savefig(out_path3, dpi=600, bbox_inches='tight')
                print(f"Figure saved to {out_path3}")
            
            plt.show()
    
    def plot_volume_heatmap(self, results, output_file=None):
        """
        Create a heatmap of volume as a function of width and pitch
        
        Parameters:
        -----------
        results : DataFrame
            Results from compute_all_volumes()
        output_file : str, optional
            Path to save the figure
        """
        if results is None or len(results) == 0:
            print("Error: No results to plot")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Pivot data for heatmaps (convert width to nm for display)
        results_display = results.copy()
        results_display['width_nm'] = results_display['width_um'] * 1000
        
        # Heatmap 1: Single wire volume
        pivot_single = results_display.pivot_table(
            values='single_wire_volume_um3', 
            index='pitch_um', 
            columns='width_nm'
        )
        
        im1 = ax1.imshow(pivot_single.values, aspect='auto', cmap='viridis')
        ax1.set_xticks(np.arange(len(pivot_single.columns)))
        ax1.set_yticks(np.arange(len(pivot_single.index)))
        ax1.set_xticklabels([f'{int(w)}' for w in pivot_single.columns])
        ax1.set_yticklabels([f'{int(p)}' for p in pivot_single.index])
        ax1.set_xlabel('Nominal Width (nm)', fontsize=12)
        ax1.set_ylabel('Pitch (µm)', fontsize=12)
        
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Volume (µm³)', fontsize=12)
        
        for i in range(len(pivot_single.index)):
            for j in range(len(pivot_single.columns)):
                text = ax1.text(j, i, f'{pivot_single.values[i, j]:.1f}',
                             ha="center", va="center", color="white", fontsize=9)
        
        # Heatmap 2: Total array volume
        pivot_total = results_display.pivot_table(
            values='total_array_volume_um3', 
            index='pitch_um', 
            columns='width_nm'
        )
        
        im2 = ax2.imshow(pivot_total.values, aspect='auto', cmap='plasma')
        ax2.set_xticks(np.arange(len(pivot_total.columns)))
        ax2.set_yticks(np.arange(len(pivot_total.index)))
        ax2.set_xticklabels([f'{int(w)}' for w in pivot_total.columns])
        ax2.set_yticklabels([f'{int(p)}' for p in pivot_total.index])
        ax2.set_xlabel('Nominal Width (nm)', fontsize=12)
        ax2.set_ylabel('Pitch (µm)', fontsize=12)
        
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('Volume (µm³)', fontsize=12)
        
        for i in range(len(pivot_total.index)):
            for j in range(len(pivot_total.columns)):
                text = ax2.text(j, i, f'{pivot_total.values[i, j]:.0f}',
                             ha="center", va="center", color="white", fontsize=9)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {output_file}")
        
        plt.show()


def main():
    """Main execution function"""
    
    print("=" * 60)
    print("Nanowire Deposition Volume Analysis")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = NanowireVolumeAnalyzer()
    
    # File paths
    stats_dir = r"D:\Users\thoma\EPFL\Master\MA3\Semester_Project_LMSC\Measures\AFM\Stats"
    height_file = Path(stats_dir) / "Median_Height.xlsx"
    fwhm_file = Path(stats_dir) / "Profiles.xlsx"
    
    print(f"\nLoading data from:")
    print(f"  Height: {height_file}")
    print(f"  FWHM: {fwhm_file}")
    
    # Load data
    height_data = analyzer.load_height_data(str(height_file))
    fwhm_data = analyzer.load_fwhm_data(str(fwhm_file))
    
    if height_data is not None and fwhm_data is not None:
        # Merge data
        print("\n" + "=" * 60)
        print("Merging height and FWHM data...")
        print("=" * 60)
        analyzer.merge_data()
        
        # Compute volumes
        print("\n" + "=" * 60)
        print("Computing volumes...")
        print("=" * 60)
        results = analyzer.compute_all_volumes()
        
        if results is not None:
            print("\nVolume calculation complete!")
            print("\n" + "=" * 60)
            print("Results Summary:")
            print("=" * 60)
            print(results[['width_um', 'pitch_um', 'height_um', 'num_wires', 
                          'single_wire_volume_um3', 'mask_volume_um3', 
                          'total_array_volume_um3']].to_string())
            
            # Save results
            output_csv = Path(stats_dir) / "nanowire_volumes_results.csv"
            results.to_csv(output_csv, index=False)
            print(f"\nResults saved to: {output_csv}")
            
            # Generate plots
            print("\n" + "=" * 60)
            print("Generating plots...")
            print("=" * 60)
            
            plot_dir = Path(stats_dir)
            analyzer.plot_volume_vs_width(results, str(plot_dir))
            analyzer.plot_volume_heatmap(results, str(plot_dir / "volume_heatmap.png"))
            
            print("\n" + "=" * 60)
            print("Analysis complete!")
            print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("ERROR: Could not load data files")
        print("=" * 60)
        print("\nPlease check:")
        print("1. File paths are correct")
        print("2. Excel files exist in the Stats folder")
        print("3. File names match: 'Median_Height.xlsx' and 'Profiles.xlsx'")


if __name__ == "__main__":
    main()
