# -*- coding: utf-8 -*-
"""
Created on Fri Nov 14 10:11:51 2025

@author: RKGoktas
Modified plot_results function from HBV_Land
14.11.2025
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import os
import datetime
import matplotlib.dates as mdates
import pandas as pd

def plot_results(model, output_file=None, show_plots=True, exclude_warmup=True):
        """
        Plot model results with customized layout and additional figures.
        
        Parameters:
        -----------
        output_file : str, optional
            If provided, save the plot to this file
        show_plots : bool, default True
            Whether to display the plots
        exclude_warmup : bool, default True
            Whether to exclude the warmup period from the plots
        """
        # --- Create directory if it doesn't exist ---
        if output_file is not None:
            output_dir = os.path.dirname(output_file)
            if output_dir:  # only attempt if there's a directory part
                os.makedirs(output_dir, exist_ok=True)
        if model.results is None:
            raise ValueError("No results to plot. Run the model first.")
            
        # Determine the warmup period index
        warmup_idx = 0
        
        if exclude_warmup:
            if hasattr(model, 'warmup_end') and model.warmup_end is not None:
                # If warmup_end is stored in the model and dates are available
                if 'dates' in model.results:
                    dates = model.results['dates']
                    # Find the index of the first date after warmup_end
                    if isinstance(dates[0], (datetime.datetime, np.datetime64)):
                        warmup_idx = np.sum(dates <= model.warmup_end)
                        print(f"Excluding data up to {model.warmup_end} ({warmup_idx} timesteps) as warmup period.")
                    else:
                        # Default to 10% if dates are not datetime objects
                        warmup_idx = int(len(dates) * 0.1)
                        print(f"Dates are not datetime objects. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
                else:
                    # Default to 10% if no dates available
                    warmup_idx = int(len(model.results['precipitation']) * 0.1)
                    print(f"No dates found in results. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
            else:
                # Default: exclude first 10% of the data
                warmup_idx = int(len(model.results['precipitation']) * 0.1)
                print(f"No warmup_end specified. Excluding first {warmup_idx} timesteps (10% of data) as warmup period.")
        else:
            print("Including entire simulation period (including warmup period)")
        
        # Create a figure with multiple subplots
        fig = plt.figure(figsize=(12, 28))  # Increased height for more subplots
        
        # Define subplots layout (now 9 subplots)
        axs = []
        axs.append(fig.add_subplot(11, 1, 1))   # Precipitation
        axs.append(fig.add_subplot(11, 1, 2))   # Temperature
        axs.append(fig.add_subplot(11, 1, 3))   # Snow pack and liquid water
        axs.append(fig.add_subplot(11, 1, 4))   # Runoff from snow
        axs.append(fig.add_subplot(11, 1, 5))   # Potential and actual ET
        axs.append(fig.add_subplot(11, 1, 6))   # Soil moisture
        axs.append(fig.add_subplot(11, 1, 7))   # Recharge (output from soil to response)
        axs.append(fig.add_subplot(11, 1, 8))   # Groundwater storages
        axs.append(fig.add_subplot(11, 1, 9))   # Discharge components and total
        axs.append(fig.add_subplot(11, 1, 10))  # Discharge components and total
        axs.append(fig.add_subplot(11, 1, 11))  # Discharge components and total

        # Get dates for x-axis
        dates = model.results['dates'][warmup_idx:] if warmup_idx > 0 else model.results['dates']
        if isinstance(dates[0], (datetime.datetime, np.datetime64)):
            date_formatter = DateFormatter('%Y-%m-%d')
            is_datetime = True
        else:
            is_datetime = False
        
        # Function to get data with warmup period excluded
        def get_data(key):
            return model.results[key][warmup_idx:] if warmup_idx > 0 else model.results[key]
        
        # 1. Precipitation
        ax1 = axs[0]
        ax1.bar(dates, get_data('precipitation'), color='skyblue', label='Precipitation')
        ax1.set_ylabel('Precipitation (mm)')
        ax1.set_title('Precipitation')
        ax1.legend(loc='upper right')
        
        # 2. Temperature with TT threshold
        ax2 = axs[1]
        ax2.plot(dates, get_data('temperature'), color='red', label='Temperature')
        ax2.axhline(y=model.params['snow']['TT']['default'], color='gray', linestyle='--', 
                label=f"TT Threshold ({model.params['snow']['TT']['default']}°C)")
        ax2.set_ylabel('Temperature (°C)')
        ax2.set_title('Temperature')
        ax2.legend(loc='upper right')
        
        # 3. Snow pack and liquid water
        ax3 = axs[2]
        ax3.plot(dates, get_data('snowpack'), color='blue', label='Snow Pack')
        ax3.plot(dates, get_data('liquid_water'), color='lightblue', label='Liquid Water')
        ax3.set_ylabel('Water (mm)')
        ax3.set_title('Snow Pack and Liquid Water Content')
        ax3.legend(loc='upper right')
        
        # 4. Runoff from snow
        ax4 = axs[3]
        ax4.plot(dates, get_data('runoff_from_snow'), color='skyblue', label='Runoff from Snow')
        ax4.set_ylabel('Runoff (mm/day)')
        ax4.set_title('Runoff from the Snow Routine')
        ax4.legend(loc='upper right')
        
        # 5. Potential and actual ET
        ax5 = axs[4]
        ax5.plot(dates, get_data('potential_et'), color='orange', label='Potential ET')
        ax5.plot(dates, get_data('actual_et'), color='green', label='Actual ET')
        ax5.set_ylabel('ET (mm/day)')
        ax5.set_title('Potential and Actual Evapotranspiration')
        ax5.legend(loc='upper right')
        
        # 6. Soil moisture
        ax6 = axs[5]
        ax6.plot(dates, get_data('soil_moisture'), color='brown', label='Soil Moisture')
        ax6.axhline(y=model.params['soil']['FC']['default'], color='gray', linestyle='--', 
                label=f"Field Capacity ({model.params['soil']['FC']['default']:.2f} mm)")
        ax6.set_ylabel('Soil Moisture (mm)')
        ax6.set_title('Soil Moisture')
        ax6.legend(loc='upper right')
        
        # 7. Recharge (output from soil to response routine)
        ax7 = axs[6]
        ax7.plot(dates, get_data('recharge'), color='purple',linewidth=0.5, label='Recharge')
        ax7.plot(dates, get_data('runoff_soil'), color='red',linewidth=0.5, label='Runoff (overflow from soil)')
        ax7.set_ylabel('Water (mm/day)')
        ax7.set_title('Soil Output to the Response Routine')
        ax7.legend(loc='upper right')
        
        # 8. upper storages
        ax8 = axs[7]
        ax8.plot(dates, get_data('upper_storage'), color='lightcoral', label='Upper Storage')
        ax8.axhline(y=model.params['response']['UZL']['default'], color='gray', linestyle='--', label='Fast Response Threshold (ULZ)')
        ax8.set_ylabel('Storage (mm)')
        ax8.set_title('Upper Tank Storages')
        ax8.legend(loc='upper right')
        
        # 9. Groundwater storages
        ax9 = axs[8]
        ax9.plot(dates, get_data('lower_storage'), color='darkblue', label='Lower Storage')
        ax9.set_ylabel('Storage (mm)')
        ax9.set_title('Lower Tank Storages')
        ax9.legend(loc='upper right')
        
        # 10. Discharge Components (Stacked)
        ax10 = axs[9]
        
        # Stackplot with components only
        ax10.stackplot(dates,
                    get_data('baseflow'),
                    get_data('intermediate_flow'),
                    get_data('quick_flow'),
                    labels=['Baseflow', 'Intermediate Flow', 'Quick Flow'],
                    colors=['royalblue', 'darkorange', 'tomato'])
        
        # Add total discharge line
        ax10.plot(dates, get_data('discharge'), 
                color='black', linestyle=':', linewidth=0.5,
                label='Total Discharge (sum)')
        
        ax10.set_ylabel('Flow (mm/day)')
        ax10.set_title('Runoff Components (Stacked)')
        ax10.legend(loc='upper right')
        
        # 11. Discharge Comparison (Total vs Observed)
        ax11 = axs[10]
        
        # Plot simulated total
        ax11.plot(dates, get_data('discharge'), 
                color='darkgreen', linewidth=2,
                label='Simulated Discharge')
        
        # Plot observed if available
        if 'observed_q' in model.results:
            ax11.plot(dates, get_data('observed_q'), 
                    color='black', linestyle='--', linewidth=1.5,
                    label='Observed Discharge')
            
            # Add performance metrics to title
            if hasattr(model, 'performance_metrics'):
                metrics = model.performance_metrics
                ax11.set_title(
                    f"Discharge Comparison (NSE: {metrics['NSE']:.2f}, KGE: {metrics['KGE']:.2f}, PBIAS: {metrics['PBIAS']:.2f}) "
                    
                )
            else: 
                ax11.set_title('Discharge Comparison')
        
        ax11.set_ylabel('Discharge (mm/day)')
        ax11.set_xlabel('Date')
        
        ax11.legend(loc='upper right')
        
        # Format x-axis dates if available
        if is_datetime:
            for ax in axs:
                ax.xaxis.set_major_formatter(date_formatter)
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {output_file}")
            
        if show_plots:
            plt.show()
        return None  
    
def plot_results_r(model, output_file=None, show_plots=True, exclude_warmup=True):
        """
        Plot model results with customized layout and additional figures.
        Redacted version of the original plot_results (Recep Kaya Goktas, 14.11.2025)
        
        Parameters:
        -----------
        output_file : str, optional
            If provided, save the plot to this file
        show_plots : bool, default True
            Whether to display the plots
        exclude_warmup : bool, default True
            Whether to exclude the warmup period from the plots
        """
        # --- Create directory if it doesn't exist ---
        if output_file is not None:
            output_dir = os.path.dirname(output_file)
            if output_dir:  # only attempt if there's a directory part
                os.makedirs(output_dir, exist_ok=True)
        if model.results is None:
            raise ValueError("No results to plot. Run the model first.")
            
        # Determine the warmup period index
        warmup_idx = 0
        
        if exclude_warmup:
            if hasattr(model, 'warmup_end') and model.warmup_end is not None:
                # If warmup_end is stored in the model and dates are available
                if 'dates' in model.results:
                    dates = model.results['dates']
                    # Find the index of the first date after warmup_end
                    if isinstance(dates[0], (datetime.datetime, np.datetime64)):
                        warmup_idx = np.sum(dates <= model.warmup_end)
                        print(f"Excluding data up to {model.warmup_end} ({warmup_idx} timesteps) as warmup period.")
                    else:
                        # Default to 10% if dates are not datetime objects
                        warmup_idx = int(len(dates) * 0.1)
                        print(f"Dates are not datetime objects. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
                else:
                    # Default to 10% if no dates available
                    warmup_idx = int(len(model.results['precipitation']) * 0.1)
                    print(f"No dates found in results. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
            else:
                # Default: exclude first 10% of the data
                warmup_idx = int(len(model.results['precipitation']) * 0.1)
                print(f"No warmup_end specified. Excluding first {warmup_idx} timesteps (10% of data) as warmup period.")
        else:
            print("Including entire simulation period (including warmup period)")
        
        # Create a figure with multiple subplots
        #fig = plt.figure(figsize=(12, 28))  # Increased height for more subplots
        fig = plt.figure(figsize=(6, 6))  # Increased height for more subplots
        
        # Define subplots layout (now 2 subplots)
        axs = []
        #axs.append(fig.add_subplot(11, 1, 1))   # Precipitation
        axs.append(fig.add_subplot(2, 1, 1))   # Precipitation
        """
        axs.append(fig.add_subplot(11, 1, 2))   # Temperature
        axs.append(fig.add_subplot(11, 1, 3))   # Snow pack and liquid water
        axs.append(fig.add_subplot(11, 1, 4))   # Runoff from snow
        axs.append(fig.add_subplot(11, 1, 5))   # Potential and actual ET
        axs.append(fig.add_subplot(11, 1, 6))   # Soil moisture
        axs.append(fig.add_subplot(11, 1, 7))   # Recharge (output from soil to response)
        axs.append(fig.add_subplot(11, 1, 8))   # Groundwater storages
        axs.append(fig.add_subplot(11, 1, 9))   # Discharge components and total
        axs.append(fig.add_subplot(11, 1, 10))  # Discharge components and total
        """
        #axs.append(fig.add_subplot(11, 1, 11))  # Discharge components and total
        axs.append(fig.add_subplot(2, 1, 2))  # Discharge components and total

        # Get dates for x-axis
        dates = model.results['dates'][warmup_idx:] if warmup_idx > 0 else model.results['dates']
        if isinstance(dates[0], (datetime.datetime, np.datetime64)):
            date_formatter = DateFormatter('%m-%Y')
            is_datetime = True
        else:
            is_datetime = False
        
        # Function to get data with warmup period excluded
        def get_data(key):
            return model.results[key][warmup_idx:] if warmup_idx > 0 else model.results[key]
        
        # 1. Precipitation
       
        # Convert dates to Matplotlib numerical format
        numeric_dates = mdates.date2num(dates)
        
        ax1 = axs[0]
        ax1.bar(dates, get_data('precipitation'), color='skyblue', label='Yağış', width=np.timedelta64(25, 'D'))
        #ax1.bar(numeric_dates, get_data('precipitation'), color='skyblue', label='Yağış', width=25)
        ax1.set_ylabel('Yağış (mm/ay)')
        ax1.set_title('Yağış')
        # Apply date formatting
        #if is_datetime:
        #    ax1.xaxis.set_major_formatter(DateFormatter('%m-%Y'))
        #ax1.legend(loc='upper left')
        """
        # 2. Temperature with TT threshold
        ax2 = axs[1]
        ax2.plot(dates, get_data('temperature'), color='red', label='Temperature')
        ax2.axhline(y=model.params['snow']['TT']['default'], color='gray', linestyle='--', 
                label=f"TT Threshold ({model.params['snow']['TT']['default']}°C)")
        ax2.set_ylabel('Temperature (°C)')
        ax2.set_title('Temperature')
        ax2.legend(loc='upper right')
        
        # 3. Snow pack and liquid water
        ax3 = axs[2]
        ax3.plot(dates, get_data('snowpack'), color='blue', label='Snow Pack')
        ax3.plot(dates, get_data('liquid_water'), color='lightblue', label='Liquid Water')
        ax3.set_ylabel('Water (mm)')
        ax3.set_title('Snow Pack and Liquid Water Content')
        ax3.legend(loc='upper right')
        
        # 4. Runoff from snow
        ax4 = axs[3]
        ax4.plot(dates, get_data('runoff_from_snow'), color='skyblue', label='Runoff from Snow')
        ax4.set_ylabel('Runoff (mm/day)')
        ax4.set_title('Runoff from the Snow Routine')
        ax4.legend(loc='upper right')
        
        # 5. Potential and actual ET
        ax5 = axs[4]
        ax5.plot(dates, get_data('potential_et'), color='orange', label='Potential ET')
        ax5.plot(dates, get_data('actual_et'), color='green', label='Actual ET')
        ax5.set_ylabel('ET (mm/day)')
        ax5.set_title('Potential and Actual Evapotranspiration')
        ax5.legend(loc='upper right')
        
        # 6. Soil moisture
        ax6 = axs[5]
        ax6.plot(dates, get_data('soil_moisture'), color='brown', label='Soil Moisture')
        ax6.axhline(y=model.params['soil']['FC']['default'], color='gray', linestyle='--', 
                label=f"Field Capacity ({model.params['soil']['FC']['default']:.2f} mm)")
        ax6.set_ylabel('Soil Moisture (mm)')
        ax6.set_title('Soil Moisture')
        ax6.legend(loc='upper right')
        
        # 7. Recharge (output from soil to response routine)
        ax7 = axs[6]
        ax7.plot(dates, get_data('recharge'), color='purple',linewidth=0.5, label='Recharge')
        ax7.plot(dates, get_data('runoff_soil'), color='red',linewidth=0.5, label='Runoff (overflow from soil)')
        ax7.set_ylabel('Water (mm/day)')
        ax7.set_title('Soil Output to the Response Routine')
        ax7.legend(loc='upper right')
        
        # 8. upper storages
        ax8 = axs[7]
        ax8.plot(dates, get_data('upper_storage'), color='lightcoral', label='Upper Storage')
        ax8.axhline(y=model.params['response']['UZL']['default'], color='gray', linestyle='--', label='Fast Response Threshold (ULZ)')
        ax8.set_ylabel('Storage (mm)')
        ax8.set_title('Upper Tank Storages')
        ax8.legend(loc='upper right')
        
        # 9. Groundwater storages
        ax9 = axs[8]
        ax9.plot(dates, get_data('lower_storage'), color='darkblue', label='Lower Storage')
        ax9.set_ylabel('Storage (mm)')
        ax9.set_title('Lower Tank Storages')
        ax9.legend(loc='upper right')
        
        # 10. Discharge Components (Stacked)
        ax10 = axs[9]
        
        # Stackplot with components only
        ax10.stackplot(dates,
                    get_data('baseflow'),
                    get_data('intermediate_flow'),
                    get_data('quick_flow'),
                    labels=['Baseflow', 'Intermediate Flow', 'Quick Flow'],
                    colors=['royalblue', 'darkorange', 'tomato'])
        
        # Add total discharge line
        ax10.plot(dates, get_data('discharge'), 
                color='black', linestyle=':', linewidth=0.5,
                label='Total Discharge (sum)')
        
        ax10.set_ylabel('Flow (mm/day)')
        ax10.set_title('Runoff Components (Stacked)')
        ax10.legend(loc='upper right')
        
        # 11. Discharge Comparison (Total vs Observed)
        ax11 = axs[10]
        
        # Plot simulated total
        ax11.plot(dates, get_data('discharge'), 
                color='darkgreen', linewidth=2,
                label='Simulated Discharge')
        
        # Plot observed if available
        if 'observed_q' in model.results:
            ax11.plot(dates, get_data('observed_q'), 
                    color='black', linestyle='--', linewidth=1.5,
                    label='Observed Discharge')
            
            # Add performance metrics to title
            if hasattr(model, 'performance_metrics'):
                metrics = model.performance_metrics
                ax11.set_title(
                    f"Discharge Comparison (NSE: {metrics['NSE']:.2f}, KGE: {metrics['KGE']:.2f}, PBIAS: {metrics['PBIAS']:.2f}) "
                    
                )
            else: 
                ax11.set_title('Discharge Comparison')
        
        ax11.set_ylabel('Discharge (mm/day)')
        ax11.set_xlabel('Date')
        
        ax11.legend(loc='upper right')
        """
        # 2. Discharge Comparison (Total vs Observed)
        ax2 = axs[1]
        
        # Plot simulated total
        ax2.plot(dates, get_data('discharge'), 
                color='darkgreen', linewidth=1,
                label='Model')
        
        # Plot observed if available
        if 'observed_q' in model.results:
            ax2.plot(dates, get_data('observed_q'), 
                    color='black', linestyle='--', linewidth=0.5,
                    label='Gözlem')
            
            # Add performance metrics to title
            if hasattr(model, 'performance_metrics'):
                metrics = model.performance_metrics
                ax2.set_title(
                    f"Akım (NSE: {metrics['NSE']:.2f}, KGE: {metrics['KGE']:.2f}, PBIAS: {metrics['PBIAS']:.2f}) "
                    
                )
            else: 
                ax2.set_title('Akım')
        
        ax2.set_ylabel('Akım (mm/ay)')
        #ax2.set_xlabel('Tarih')
        
        #ax2.legend(loc='upper left')
        ax2.legend()
        # Format x-axis dates if available
        if is_datetime:
            for ax in axs:
                ax.xaxis.set_major_formatter(date_formatter)
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {output_file}")
            
        if show_plots:
            plt.show()
        return None  
    
def plot_volQ(model, area, output_file=None, show_plots=True, exclude_warmup=True):
        """
        Plot model results with customized layout and additional figures.
        Modified from plot_results_r (the redacted version of the original plot_results)
        Plots discharge and observed flow values in units pf hm3/ay. (Recep Kaya Goktas, 19.11.2025)
        
        Parameters:
        -----------
        model: the HBV_land model object
        area: the subcatchment area (km2)
        output_file : str, optional
            If provided, save the plot to this file
        show_plots : bool, default True
            Whether to display the plots
        exclude_warmup : bool, default True
            Whether to exclude the warmup period from the plots
        """
        # --- Create directory if it doesn't exist ---
        if output_file is not None:
            output_dir = os.path.dirname(output_file)
            if output_dir:  # only attempt if there's a directory part
                os.makedirs(output_dir, exist_ok=True)
        if model.results is None:
            raise ValueError("No results to plot. Run the model first.")
            
        # Determine the warmup period index
        warmup_idx = 0
        
        if exclude_warmup:
            if hasattr(model, 'warmup_end') and model.warmup_end is not None:
                # If warmup_end is stored in the model and dates are available
                if 'dates' in model.results:
                    dates = model.results['dates']
                    # Find the index of the first date after warmup_end
                    if isinstance(dates[0], (datetime.datetime, np.datetime64)):
                        warmup_idx = np.sum(dates <= model.warmup_end)
                        print(f"Excluding data up to {model.warmup_end} ({warmup_idx} timesteps) as warmup period.")
                    else:
                        # Default to 10% if dates are not datetime objects
                        warmup_idx = int(len(dates) * 0.1)
                        print(f"Dates are not datetime objects. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
                else:
                    # Default to 10% if no dates available
                    warmup_idx = int(len(model.results['precipitation']) * 0.1)
                    print(f"No dates found in results. Defaulting to exclude first {warmup_idx} timesteps (10% of data) as warmup period.")
            else:
                # Default: exclude first 10% of the data
                warmup_idx = int(len(model.results['precipitation']) * 0.1)
                print(f"No warmup_end specified. Excluding first {warmup_idx} timesteps (10% of data) as warmup period.")
        else:
            print("Including entire simulation period (including warmup period)")
        
        # Create a figure with multiple subplots
        #fig = plt.figure(figsize=(12, 28))  # Increased height for more subplots
        fig = plt.figure(figsize=(6, 3))  # Increased height for more subplots
        
        # Define subplots layout (now 1 subplots)
        axs = []
        #axs.append(fig.add_subplot(11, 1, 1))   # Precipitation
        axs.append(fig.add_subplot(1, 1, 1))   # Monthly Q
        """
        axs.append(fig.add_subplot(11, 1, 2))   # Temperature
        axs.append(fig.add_subplot(11, 1, 3))   # Snow pack and liquid water
        axs.append(fig.add_subplot(11, 1, 4))   # Runoff from snow
        axs.append(fig.add_subplot(11, 1, 5))   # Potential and actual ET
        axs.append(fig.add_subplot(11, 1, 6))   # Soil moisture
        axs.append(fig.add_subplot(11, 1, 7))   # Recharge (output from soil to response)
        axs.append(fig.add_subplot(11, 1, 8))   # Groundwater storages
        axs.append(fig.add_subplot(11, 1, 9))   # Discharge components and total
        axs.append(fig.add_subplot(11, 1, 10))  # Discharge components and total
        """
        #axs.append(fig.add_subplot(11, 1, 11))  # Discharge components and total
        #axs.append(fig.add_subplot(2, 1, 2))  # Discharge components and total

        # Get dates for x-axis
        dates = model.results['dates'][warmup_idx:] if warmup_idx > 0 else model.results['dates']
        if isinstance(dates[0], (datetime.datetime, np.datetime64)):
            date_formatter = DateFormatter('%m-%Y')
            is_datetime = True
        else:
            is_datetime = False
        
        # Function to get data with warmup period excluded
        def get_data(key):
            return model.results[key][warmup_idx:] if warmup_idx > 0 else model.results[key]
        """
        # 1. Precipitation
       
        # Convert dates to Matplotlib numerical format
        numeric_dates = mdates.date2num(dates)
        
        ax1 = axs[0]
        ax1.bar(dates, get_data('precipitation'), color='skyblue', label='Yağış', width=np.timedelta64(25, 'D'))
        #ax1.bar(numeric_dates, get_data('precipitation'), color='skyblue', label='Yağış', width=25)
        ax1.set_ylabel('Yağış (mm/ay)')
        ax1.set_title('Yağış')
        # Apply date formatting
        #if is_datetime:
        #    ax1.xaxis.set_major_formatter(DateFormatter('%m-%Y'))
        #ax1.legend(loc='upper left')
        """
        """
        # 2. Temperature with TT threshold
        ax2 = axs[1]
        ax2.plot(dates, get_data('temperature'), color='red', label='Temperature')
        ax2.axhline(y=model.params['snow']['TT']['default'], color='gray', linestyle='--', 
                label=f"TT Threshold ({model.params['snow']['TT']['default']}°C)")
        ax2.set_ylabel('Temperature (°C)')
        ax2.set_title('Temperature')
        ax2.legend(loc='upper right')
        
        # 3. Snow pack and liquid water
        ax3 = axs[2]
        ax3.plot(dates, get_data('snowpack'), color='blue', label='Snow Pack')
        ax3.plot(dates, get_data('liquid_water'), color='lightblue', label='Liquid Water')
        ax3.set_ylabel('Water (mm)')
        ax3.set_title('Snow Pack and Liquid Water Content')
        ax3.legend(loc='upper right')
        
        # 4. Runoff from snow
        ax4 = axs[3]
        ax4.plot(dates, get_data('runoff_from_snow'), color='skyblue', label='Runoff from Snow')
        ax4.set_ylabel('Runoff (mm/day)')
        ax4.set_title('Runoff from the Snow Routine')
        ax4.legend(loc='upper right')
        
        # 5. Potential and actual ET
        ax5 = axs[4]
        ax5.plot(dates, get_data('potential_et'), color='orange', label='Potential ET')
        ax5.plot(dates, get_data('actual_et'), color='green', label='Actual ET')
        ax5.set_ylabel('ET (mm/day)')
        ax5.set_title('Potential and Actual Evapotranspiration')
        ax5.legend(loc='upper right')
        
        # 6. Soil moisture
        ax6 = axs[5]
        ax6.plot(dates, get_data('soil_moisture'), color='brown', label='Soil Moisture')
        ax6.axhline(y=model.params['soil']['FC']['default'], color='gray', linestyle='--', 
                label=f"Field Capacity ({model.params['soil']['FC']['default']:.2f} mm)")
        ax6.set_ylabel('Soil Moisture (mm)')
        ax6.set_title('Soil Moisture')
        ax6.legend(loc='upper right')
        
        # 7. Recharge (output from soil to response routine)
        ax7 = axs[6]
        ax7.plot(dates, get_data('recharge'), color='purple',linewidth=0.5, label='Recharge')
        ax7.plot(dates, get_data('runoff_soil'), color='red',linewidth=0.5, label='Runoff (overflow from soil)')
        ax7.set_ylabel('Water (mm/day)')
        ax7.set_title('Soil Output to the Response Routine')
        ax7.legend(loc='upper right')
        
        # 8. upper storages
        ax8 = axs[7]
        ax8.plot(dates, get_data('upper_storage'), color='lightcoral', label='Upper Storage')
        ax8.axhline(y=model.params['response']['UZL']['default'], color='gray', linestyle='--', label='Fast Response Threshold (ULZ)')
        ax8.set_ylabel('Storage (mm)')
        ax8.set_title('Upper Tank Storages')
        ax8.legend(loc='upper right')
        
        # 9. Groundwater storages
        ax9 = axs[8]
        ax9.plot(dates, get_data('lower_storage'), color='darkblue', label='Lower Storage')
        ax9.set_ylabel('Storage (mm)')
        ax9.set_title('Lower Tank Storages')
        ax9.legend(loc='upper right')
        
        # 10. Discharge Components (Stacked)
        ax10 = axs[9]
        
        # Stackplot with components only
        ax10.stackplot(dates,
                    get_data('baseflow'),
                    get_data('intermediate_flow'),
                    get_data('quick_flow'),
                    labels=['Baseflow', 'Intermediate Flow', 'Quick Flow'],
                    colors=['royalblue', 'darkorange', 'tomato'])
        
        # Add total discharge line
        ax10.plot(dates, get_data('discharge'), 
                color='black', linestyle=':', linewidth=0.5,
                label='Total Discharge (sum)')
        
        ax10.set_ylabel('Flow (mm/day)')
        ax10.set_title('Runoff Components (Stacked)')
        ax10.legend(loc='upper right')
        
        # 11. Discharge Comparison (Total vs Observed)
        ax11 = axs[10]
        
        # Plot simulated total
        ax11.plot(dates, get_data('discharge'), 
                color='darkgreen', linewidth=2,
                label='Simulated Discharge')
        
        # Plot observed if available
        if 'observed_q' in model.results:
            ax11.plot(dates, get_data('observed_q'), 
                    color='black', linestyle='--', linewidth=1.5,
                    label='Observed Discharge')
            
            # Add performance metrics to title
            if hasattr(model, 'performance_metrics'):
                metrics = model.performance_metrics
                ax11.set_title(
                    f"Discharge Comparison (NSE: {metrics['NSE']:.2f}, KGE: {metrics['KGE']:.2f}, PBIAS: {metrics['PBIAS']:.2f}) "
                    
                )
            else: 
                ax11.set_title('Discharge Comparison')
        
        ax11.set_ylabel('Discharge (mm/day)')
        ax11.set_xlabel('Date')
        
        ax11.legend(loc='upper right')
        """
        # 2. Discharge Comparison (Total vs Observed)
        ax = axs[0]
               
        # Plot simulated total
        ax.plot(dates, get_data('discharge')*area*1E-3, 
                color='darkgreen', linewidth=1,
                label='Model')
        
        # Plot observed if available
        if 'observed_q' in model.results:
            ax.plot(dates, get_data('observed_q')*area*1E-3, 
                    color='black', linestyle='--', linewidth=0.5,
                    label='Gözlem')
            
            # Add performance metrics to title
            if hasattr(model, 'performance_metrics'):
                metrics = model.performance_metrics
                ax.set_title(
                    f"Akım (NSE: {metrics['NSE']:.2f}, KGE: {metrics['KGE']:.2f}, PBIAS: {metrics['PBIAS']:.2f}) "
                    
                )
            else: 
                ax.set_title('Akım')
        
        ax.set_ylabel('Akım (hm3/ay)')
        #ax2.set_xlabel('Tarih')
        
        #ax2.legend(loc='upper left')
        ax.legend()
        # Format x-axis dates if available
        if is_datetime:
            for ax in axs:
                ax.xaxis.set_major_formatter(date_formatter)
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {output_file}")
            
        if show_plots:
            plt.show()
        return None  
    
def plot_ave(file, area):    
    """
    ### ENTER the required info
    file = "Sapanca_Hid_Mod_Kalb__Girdi_Verisi -254_255_256_rkg_2018_2024_SAN_137_1_D12A255_rerun"
    area = 14.46 # (km2) area of the catchment
    """
    # Load the CSV file
    df = pd.read_csv(f"./results/{file}.csv")
    
    # Convert Date column to datetime
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Extract month name
    df["Month"] = df["Date"].dt.month_name()
    
    # Calculate monthly averages
    monthly_avg_Qobs = df.groupby("Month")["ObservedQ"].mean()*area*1E-3 # hm3/ay
    monthly_avg_Qmodel = df.groupby("Month")["Discharge"].mean()*area*1E-3 # hm3/ay
    
    # Reorder months
    order = ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
    labels_tr = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
                 "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
    
    monthly_avg_Qobs = monthly_avg_Qobs.reindex(order)
    monthly_avg_Qmodel = monthly_avg_Qmodel.reindex(order)
    
    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(monthly_avg_Qobs.index, monthly_avg_Qobs.values, marker="o", label="Gözlem")
    plt.plot(monthly_avg_Qmodel.index, monthly_avg_Qmodel.values, marker="o", label="Model")
    plt.title("Aylık Ortalama Debi")
    #plt.xlabel("Ay")
    plt.ylabel("Debi (hm3/ay)")
    plt.xticks(ticks=monthly_avg_Qobs.index, labels=labels_tr, rotation=45)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'./figures/{file}_monthly_ave.jpg', dpi=300, bbox_inches='tight')
    print(f"Figure saved to {file}_monthly_ave.jpg")
    plt.show()
    
    # Extract year
    df["Year"] = df["Date"].dt.year
    
    # Calculate yearly totals for ObservedQ
    yearly_totals_Qobs = df.groupby("Year")["ObservedQ"].sum()*area*1E-3 # hm3/ay
    yearly_totals_Qmodel = df.groupby("Year")["Discharge"].sum()*area*1E-3 # hm3/ay
    
    print(yearly_totals_Qmodel)
    
    # --- Plot as bar chart ---
    plt.figure(figsize=(12,6))
    w = 0.3
    plt.bar(yearly_totals_Qobs.index - w/2, yearly_totals_Qobs.values, width=w, label="Gözlem")
    plt.bar(yearly_totals_Qmodel.index + w/2, yearly_totals_Qmodel.values, width=w, label="Model")
    plt.title("Yıllık Toplam Debi")
    #plt.xlabel("Yıl")
    plt.ylabel("Debi (hm3/yıl)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'./figures/{file}_yearly_ave.jpg', dpi=300, bbox_inches='tight')
    print(f"Figure saved to {file}_yearly_ave.jpg")
    plt.show()
    
    yearly_totals = df.groupby("Year")[["ObservedQ", "Discharge"]].sum()
    print(yearly_totals_Qobs)