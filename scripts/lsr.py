import numpy as np
import pandas as pd
import pinocchio as pin
from clean_data import process_robot_data
from scipy.optimize import lsq_linear

def get_urdf_parameters(model):
    """Extract dynamic parameters from Pinocchio model"""
    params = []
    for i in range(1, model.njoints):  # Skip universe joint
        inertia = model.inertias[i]
        # Mass
        params.append(inertia.mass)
        # First moment (mass * COM)
        params.extend(inertia.mass * inertia.lever)
        # Inertia tensor (6 components: Ixx, Ixy, Iyy, Ixz, Iyz, Izz)
        I = inertia.inertia
        params.extend([I[0,0], I[0,1], I[1,1], I[0,2], I[1,2], I[2,2]])
    return np.array(params)

joint_data = process_robot_data("src/duatic_sysid/data", cutoff_freq=5)

# from clean_data import plot_filtering_comparison

# plot_filtering_comparison("src/duatic_sysid/data", cutoff_freq=10)

model = pin.buildModelFromUrdf("src/duatic_sysid/urdf/dynaarm_standalone_orig.urdf")
data = model.createData()
model.gravity.linear = np.array([0.0, 0.0, -9.81])

n_joints = model.nv
Y_list = []
tau_pred_list = []

# Compute Y matrix and predicted torques
for i in range(len(joint_data["time"])):
    q_i = joint_data["q"][i, :]
    qd_i = joint_data["qd"][i, :]
    qdd_i = joint_data["qdd"][i, :]
    
    Y = pin.computeJointTorqueRegressor(model, data, q_i, qd_i, qdd_i)
    Y_list.append(Y)
    
    tau_pred = pin.rnea(model, data, q_i, qd_i, qdd_i)
    tau_pred_list.append(tau_pred)
    
    
tau_predicted = np.array(tau_pred_list)
tau_actual = np.array(joint_data["tau"])
Y_matrix = np.array(Y_list)


# X_lsr = Y_matrix
# Y_lsr = tau_actual
# print("X.shape:", X_lsr.shape)
# print("Y.shape:", Y_lsr.shape)

# n_timesteps, n_joints, n_params = Y_matrix.shape
# X_stacked = Y_matrix.reshape(-1, n_params)  # Shape: (n_timesteps * n_joints, n_params)
# Y_stacked = tau_actual.reshape(-1)  # Shape: (n_timesteps * n_joints,)

# Get nominal parameters and create bounds
nominal_params = get_urdf_parameters(model)
n_params = len(nominal_params)

# Create bounds: ±50% around nominal (works for positive and negative)
bound_margin = 0.5
delta = np.abs(nominal_params) * bound_margin

# Ensure minimum bound width
min_delta = 1e-4
delta = np.maximum(delta, min_delta)

lower_bounds = nominal_params - delta
upper_bounds = nominal_params + delta

print(f"Number of parameters: {n_params}")
print(f"Nominal params range: [{nominal_params.min():.4f}, {nominal_params.max():.4f}]")

# Reshape for joint-wise regression
n_timesteps, n_joints, n_params = Y_matrix.shape
X_stacked = Y_matrix.reshape(-1, n_params)
Y_stacked = tau_actual.reshape(-1)

# Bounded least squares
result = lsq_linear(X_stacked, Y_stacked, bounds=(lower_bounds, upper_bounds), 
                    method='trf', verbose=2)

optimized_params = result.x

# Compute new predictions
tau_optimized = (Y_matrix @ optimized_params).reshape(-1, n_joints)

# # Calculate errors
# error_urdf = np.linalg.norm(tau_actual - tau_predicted)
# error_opt = np.sqrt(2 * result.cost)  # lsq_linear returns 0.5*||residual||^2

# print(f"\nOptimization status: {result.message}")
# print(f"URDF RMSE: {error_urdf/np.sqrt(tau_actual.size):.4f} Nm")
# print(f"Optimized RMSE: {error_opt/np.sqrt(tau_actual.size):.4f} Nm")
# print(f"Cost reduction: {error_urdf:.4f} → {error_opt:.4f}")
# print(f"Params at bounds: {np.sum(np.isclose(optimized_params, lower_bounds, atol=1e-6) | np.isclose(optimized_params, upper_bounds, atol=1e-6))}/{n_params}")


plot_tau = True
if plot_tau:
    import matplotlib.pyplot as plt

    # Create comparison plots
    fig, axes = plt.subplots(n_joints, 1, figsize=(15, 2*n_joints))
    if n_joints == 1:
        axes = [axes]

    for i in range(n_joints):
        axes[i].plot(joint_data["time"], tau_actual[:, i], label='Actual τ (filtered)', alpha=0.6, linewidth=1.2)
        axes[i].plot(joint_data["time"], tau_predicted[:, i], label='URDF τ', alpha=0.6, linewidth=1.2)
        axes[i].plot(joint_data["time"], tau_optimized[:, i], label='Optimized τ', alpha=0.6, linewidth=1.2)
        axes[i].set_ylabel(f'Joint {i+1} Torque (Nm)')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    plt.show()