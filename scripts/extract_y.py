# import pinocchio as pin
# import numpy as np
# import pandas as pd

# # Load model
# model = pin.buildModelFromUrdf("/root/ros_ws/src/error_computation/urdf/dynaarm_standalone.urdf")
# data = model.createData()
# model.gravity.linear = np.array([0.0, 0.0, -9.81])

# # Load joint data
# joint_data = pd.read_csv("/root/ros_ws/src/data_collection/logs/recorded_data/results_dynamic/trainJointData_filtered.csv")
# joint_tau = pd.read_csv("/root/ros_ws/src/data_collection/logs/recorded_data/results_dynamic/trainTauData_filtered.csv")
# print(joint_data.head())
# n_joints = model.nv  # number of velocity dimensions

# Y_list = []

# for i in range(len(joint_data)):
#     q = joint_data.iloc[i, 0:n_joints].values
#     v = joint_data.iloc[i, n_joints:2*n_joints].values
#     a = joint_data.iloc[i, 2*n_joints:3*n_joints].values
    
#     # Compute regressor
#     Y = pin.computeJointTorqueRegressor(model, data, q, v, a)
#     Y_list.append(Y)

# import pinocchio as pin
# import numpy as np
# import pandas as pd

# # Load model
# model = pin.buildModelFromUrdf("/home/dimitri/LSR Duatic/urdf/dynaarm_standalone.urdf")
# data = model.createData()
# model.gravity.linear = np.array([0.0, 0.0, -9.81])

# # Load joint data
# joint_data = pd.read_csv("/home/dimitri/LSR Duatic/data/trainJointData_filtered.csv")
# joint_tau = pd.read_csv("/home/dimitri/LSR Duatic/data/trainTauData_filtered.csv")

# print("Joint data shape: {}".format(joint_data.shape))
# print("Joint tau shape: {}".format(joint_tau.shape))

# n_joints = model.nv
# Y_list = []
# tau_pred_list = []

# # Compute Y matrix and predicted torques
# for i in range(len(joint_data)):
#     q = joint_data.iloc[i, 0:n_joints].values
#     v = joint_data.iloc[i, n_joints:2*n_joints].values
#     a = joint_data.iloc[i, 2*n_joints:3*n_joints].values
    
#     # Compute regressor
#     Y = pin.computeJointTorqueRegressor(model, data, q, v, a)
#     Y_list.append(Y)
    
#     # Compute predicted torques using RNEA
#     tau_pred = pin.rnea(model, data, q, v, a)
#     tau_pred_list.append(tau_pred)

# # Convert to numpy arrays
# tau_predicted = np.array(tau_pred_list)
# tau_actual = joint_tau.values


# import matplotlib.pyplot as plt

# # Create comparison plots
# n_joints = tau_actual.shape[1]
# fig, axes = plt.subplots(n_joints, 1, figsize=(10, 2*n_joints))

# if n_joints == 1:
#     axes = [axes]

# for i in range(n_joints):
#     axes[i].plot(tau_actual[:, i], label='Actual τ', alpha=0.4)
#     axes[i].plot(tau_predicted[:, i], label='Predicted τ', alpha=0.4, linestyle='--')
#     axes[i].set_ylabel(f'Joint {i+1} Torque (Nm)')
#     axes[i].legend()
#     axes[i].grid(True, alpha=0.3)

# axes[-1].set_xlabel('Sample Index')
# plt.tight_layout()
# plt.show()

# # Print error statistics
# print("\nError Statistics:")
# for i in range(n_joints):
#     error = tau_actual[:, i] - tau_predicted[:, i]
#     print(f"Joint {i+1} - MAE: {np.mean(np.abs(error)):.4f}, RMSE: {np.sqrt(np.mean(error**2)):.4f}")


import pinocchio as pin
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# Load model
model = pin.buildModelFromUrdf("/home/dimitri/duatic_sysid/urdf/dynaarm_standalone.urdf")
data = model.createData()
model.gravity.linear = np.array([0.0, 0.0, -9.81])

# Load joint data
joint_data = pd.read_csv("/home/dimitri/duatic_sysid/data/trainJointData_filtered.csv")
joint_tau = pd.read_csv("/home/dimitri/duatic_sysid/data/trainTauData_filtered.csv")

print("Joint data shape: {}".format(joint_data.shape))
print("Joint tau shape: {}".format(joint_tau.shape))

n_joints = model.nv
Y_list = []
tau_pred_list = []

# Compute Y matrix and predicted torques
for i in range(len(joint_data)):
    q = joint_data.iloc[i, 0:n_joints].values
    v = joint_data.iloc[i, n_joints:2*n_joints].values
    a = joint_data.iloc[i, 2*n_joints:3*n_joints].values
    
    # Compute regressor
    Y = pin.computeJointTorqueRegressor(model, data, q, v, a)
    Y_list.append(Y)
    
    # Compute predicted torques using RNEA
    tau_pred = pin.rnea(model, data, q, v, a)
    tau_pred_list.append(tau_pred)

# Convert to numpy arrays
tau_predicted = np.array(tau_pred_list)
tau_actual = joint_tau.values

# Apply Butterworth filter to predicted torques
fs = 1000  # Sampling frequency
cutoff = 50  # Cutoff frequency (adjust as needed)
order = 4  # Filter order

b, a = butter(order, cutoff / (fs / 2), btype='low')
tau_predicted_filtered = np.zeros_like(tau_predicted)

for i in range(n_joints):
    tau_predicted_filtered[:, i] = filtfilt(b, a, tau_predicted[:, i])

import matplotlib.pyplot as plt

# Create comparison plots
fig, axes = plt.subplots(n_joints, 1, figsize=(10, 2*n_joints))

if n_joints == 1:
    axes = [axes]

for i in range(n_joints):
    axes[i].plot(tau_actual[:, i], label='Actual τ', alpha=0.4)
    axes[i].plot(tau_predicted_filtered[:, i], label='Predicted τ (filtered)', alpha=0.4)
    axes[i].set_ylabel(f'Joint {i+1} Torque (Nm)')
    axes[i].legend()
    axes[i].grid(True, alpha=0.3)

axes[-1].set_xlabel('Sample Index')
plt.tight_layout()
plt.show()

# Print error statistics
print("\nError Statistics (Filtered):")
for i in range(n_joints):
    error = tau_actual[:, i] - tau_predicted_filtered[:, i]
    print(f"Joint {i+1} - MAE: {np.mean(np.abs(error)):.4f}, RMSE: {np.sqrt(np.mean(error**2)):.4f}")