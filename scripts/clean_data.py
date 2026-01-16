#!/usr/bin/env python
"""
Script to clean and process robot joint data:
- Remove rows with all zeros
- Remove duplicate timestamps
- Filter velocities with Butterworth filter
- Compute accelerations using splines
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.interpolate import CubicSpline
import os

def butter_lowpass_filter(data, cutoff=35, fs=1000, order=3):
    """
    Apply Butterworth low-pass filter to data
    
    Parameters:
    -----------
    data : array
        Input data to filter
    cutoff : float
        Cutoff frequency (Hz)
    fs : float
        Sampling frequency (Hz)
    order : int
        Filter order
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def process_robot_data(data_path, cutoff_freq=35, remove_last_n=200):
    """
    Process robot data from CSV files
    
    Parameters:
    -----------
    data_path : str
        Path to directory containing the CSV files
    cutoff_freq : float
        Cutoff frequency for Butterworth filter (Hz)
    
    Returns:
    --------
    dict containing:
        - time: time vector
        - q: joint positions (n_samples x n_joints)
        - qd: filtered joint velocities (n_samples x n_joints)
        - qdd: computed joint accelerations (n_samples x n_joints)
        - tau: joint efforts/torques (n_samples x n_joints)
    """
    
    # Load raw data
    time_file = os.path.join(data_path, "recordedTimeData.csv")
    actual_file = os.path.join(data_path, "recordedActualJointData.csv")
    
    time_data = pd.read_csv(time_file, header=None)
    actual_data = pd.read_csv(actual_file, header=None)
    
    time = time_data.values.flatten()
    n_joints = actual_data.shape[1] // 3
    
    q_raw = actual_data.iloc[:, :n_joints].values
    # qd_raw = actual_data.iloc[:, n_joints:2*n_joints].values
    tau_raw = actual_data.iloc[:, 2*n_joints:3*n_joints].values
    
    # Remove zeros and duplicates
    # non_zero_mask = ~((q_raw == 0).all(axis=1) & (qd_raw == 0).all(axis=1) & (tau_raw == 0).all(axis=1))
    non_zero_mask = ~((q_raw == 0).all(axis=1) & (tau_raw == 0).all(axis=1))
    time = time[non_zero_mask]
    q_raw = q_raw[non_zero_mask]
    # qd_raw = qd_raw[non_zero_mask]
    tau_raw = tau_raw[non_zero_mask]
    
    _, unique_indices = np.unique(time, return_index=True)
    unique_indices = np.sort(unique_indices)
    time = time[unique_indices]
    q_raw = q_raw[unique_indices]
    # qd_raw = qd_raw[unique_indices]
    tau_raw = tau_raw[unique_indices]
    
    time_grid = np.linspace(time[0], time[-1], len(time))
    f_q = interpolate.interp1d(time, q_raw, kind='linear', axis=0)
    f_tau = interpolate.interp1d(time, tau_raw, kind='linear', axis=0)
    uniform_q = f_q(time_grid)
    uniform_tau = f_tau(time_grid)
    
    # Process filtered data
    fs = 1.0 / np.mean(np.diff(time))
    q_filt = np.zeros_like(q_raw)
    qd_filt = np.zeros_like(q_raw)
    qdd_filt = np.zeros_like(q_raw)
    tau_filt = np.zeros_like(tau_raw)
    
    for i in range(n_joints):
        q_filt_uniform= butter_lowpass_filter(uniform_q[:, i], cutoff=cutoff_freq, fs=fs)
        tau_filt_uniform = butter_lowpass_filter(uniform_tau[:, i], cutoff=cutoff_freq, fs=fs)
        spline_q = CubicSpline(time_grid, q_filt_uniform)
        spline_tau = CubicSpline(time_grid, tau_filt_uniform)
        q_filt[:, i] = spline_q(time, 0)
        qd_filt[:, i] = spline_q(time, 1)
        qdd_filt[:, i] = spline_q(time, 2)
        tau_filt[:, i] = spline_tau(time, 0)


    if remove_last_n > 0 and len(time) > remove_last_n:
        time = time[:-remove_last_n]
        q_filt = q_filt[:-remove_last_n]
        qd_filt = qd_filt[:-remove_last_n]
        qdd_filt = qdd_filt[:-remove_last_n]
        tau_filt = tau_filt[:-remove_last_n]
        
    return {
        'time': time,
        'q': q_filt,
        'qd': qd_filt,
        'qdd': qdd_filt,
        'tau': tau_filt
    }
    

import matplotlib.pyplot as plt
from scipy import interpolate
def plot_filtering_comparison(data_path, cutoff_freq=35, remove_last_n=200):
    """
    Plot comparison of raw vs filtered data - ONE FIGURE PER JOINT
    
    Parameters:
    -----------
    data_path : str
        Path to directory containing the CSV files
    cutoff_freq : float
        Cutoff frequency for Butterworth filter (Hz)
    """
    import os
    import pandas as pd
    from scipy.interpolate import CubicSpline
    
    # Load raw data
    time_file = os.path.join(data_path, "recordedTimeData.csv")
    actual_file = os.path.join(data_path, "recordedActualJointData.csv")
    
    time_data = pd.read_csv(time_file, header=None)
    actual_data = pd.read_csv(actual_file, header=None)
    
    time = time_data.values.flatten()
    n_joints = actual_data.shape[1] // 3
    
    q_raw = actual_data.iloc[:, :n_joints].values
    qd_raw = actual_data.iloc[:, n_joints:2*n_joints].values
    tau_raw = actual_data.iloc[:, 2*n_joints:3*n_joints].values
    
    # Remove zeros and duplicates
    non_zero_mask = ~((q_raw == 0).all(axis=1) & (qd_raw == 0).all(axis=1) & (tau_raw == 0).all(axis=1))
    time = time[non_zero_mask]
    q_raw = q_raw[non_zero_mask]
    qd_raw = qd_raw[non_zero_mask]
    tau_raw = tau_raw[non_zero_mask]
    
    _, unique_indices = np.unique(time, return_index=True)
    unique_indices = np.sort(unique_indices)
    q_raw = q_raw[unique_indices]
    qd_raw = qd_raw[unique_indices]
    tau_raw = tau_raw[unique_indices]

    data = process_robot_data(data_path, cutoff_freq=cutoff_freq, remove_last_n=remove_last_n)
    
    # time_grid = np.linspace(time[0], time[-1], len(time))
    # f_position = interpolate.interp1d(time, q_raw, kind='linear', axis=0)
    # uniform_positions = f_position(time_grid)
    
    # # Process filtered data
    # fs = 1.0 / np.mean(np.diff(time))
    # q_filt = np.zeros_like(q_raw)
    # qd_filt = np.zeros_like(q_raw)
    # qdd_filt = np.zeros_like(q_raw)
    
    # for i in range(n_joints):
    #     q_filt[:, i] = butter_lowpass_filter(uniform_positions[:, i], cutoff=cutoff_freq, fs=fs)
    #     spline = CubicSpline(time_grid, q_filt[:, i])
    #     q_filt[:, i] = spline(time, 0)
    #     qd_filt[:, i] = spline(time, 1)
    #     qdd_filt[:, i] = spline(time, 2)


    if remove_last_n > 0 and len(time) > remove_last_n:
        q_raw = q_raw[:-remove_last_n]
        qd_raw = qd_raw[:-remove_last_n]
        tau_raw = tau_raw[:-remove_last_n]
    time = data["time"]
    q_filt = data["q"]
    qd_filt = data["qd"]
    qdd_filt = data["qdd"]
    tau_filt = data["tau"]
    
    # Create ONE FIGURE PER JOINT
    for j in range(n_joints):
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))
        
        # Position
        axes[0].plot(time, q_raw[:, j], 'b-', alpha=0.5, linewidth=1, label='Raw')
        axes[0].plot(time, q_filt[:, j], 'r-', alpha=0.5, linewidth=1, label='Filtered')
        axes[0].set_ylabel('Position (rad)', fontsize=11)
        axes[0].set_title(f'Joint {j+1} - Data Comparison', fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Velocity
        axes[1].plot(time, qd_raw[:, j], 'b-', alpha=0.5, linewidth=1., label='Raw')
        axes[1].plot(time, qd_filt[:, j], 'r-', alpha=0.5, linewidth=1, label='Filtered')
        axes[1].set_ylabel('Velocity (rad/s)', fontsize=11)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        # Acceleration
        axes[2].plot(time, qdd_filt[:, j], 'r-', linewidth=1, label='Computed')
        axes[2].set_ylabel('Acceleration (rad/s²)', fontsize=11)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
        
        # Torque
        axes[3].plot(time, tau_raw[:, j], 'b-', alpha=0.7, linewidth=1, label='Measured raw')
        axes[3].plot(time, tau_filt[:, j], 'r-', alpha=0.7, linewidth=1, label='Measured filtered')
        axes[3].set_ylabel('Torque (Nm)', fontsize=11)
        axes[3].set_xlabel('Time (s)', fontsize=11)
        axes[3].legend(fontsize=10)
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()