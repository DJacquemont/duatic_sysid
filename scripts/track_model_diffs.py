import numpy as np
import pandas as pd
import pinocchio as pin
from clean_data import process_robot_data
from scipy.optimize import lsq_linear
import matplotlib.pyplot as plt

def get_urdf_parameters(model):
    """Extract dynamic parameters from Pinocchio model"""
    params = []
    param_names = []
    
    for i in range(1, model.njoints):  # Skip universe joint
        joint_name = model.names[i]
        inertia = model.inertias[i]
        
        # Mass
        params.append(inertia.mass)
        param_names.append(f"{joint_name}_mass")
        
        # First moment (mass * COM)
        mc = inertia.mass * inertia.lever
        params.extend(mc)
        param_names.extend([f"{joint_name}_mcx", f"{joint_name}_mcy", f"{joint_name}_mcz"])
        
        # Inertia tensor (6 components: Ixx, Ixy, Iyy, Ixz, Iyz, Izz)
        I = inertia.inertia
        params.extend([I[0,0], I[0,1], I[1,1], I[0,2], I[1,2], I[2,2]])
        param_names.extend([
            f"{joint_name}_Ixx", f"{joint_name}_Ixy", f"{joint_name}_Iyy",
            f"{joint_name}_Ixz", f"{joint_name}_Iyz", f"{joint_name}_Izz"
        ])
    
    return np.array(params), param_names

def compare_models(model1, model2, name1="Model 1", name2="Model 2"):
    """Detailed comparison between two Pinocchio models"""
    print(f"\n{'='*80}")
    print(f"MODEL COMPARISON: {name1} vs {name2}")
    print(f"{'='*80}\n")
    
    params1, param_names = get_urdf_parameters(model1)
    params2, _ = get_urdf_parameters(model2)
    
    # Calculate differences
    diff = params2 - params1
    rel_diff = np.zeros_like(diff)
    
    # Compute relative differences (handle near-zero values)
    for i in range(len(params1)):
        if np.abs(params1[i]) > 1e-10:
            rel_diff[i] = (diff[i] / params1[i]) * 100
        elif np.abs(params2[i]) > 1e-10:
            rel_diff[i] = np.inf  # Changed from zero
        else:
            rel_diff[i] = 0.0  # Both are zero
    
    # Create comparison dataframe
    df = pd.DataFrame({
        'Parameter': param_names,
        name1: params1,
        name2: params2,
        'Absolute Diff': diff,
        'Relative Diff (%)': rel_diff
    })
    
    # Identify significant differences (>1% relative or >1e-4 absolute)
    significant = (np.abs(rel_diff) > 1.0) | (np.abs(diff) > 1e-4)
    
    print(f"Total parameters: {len(params1)}")
    print(f"Parameters with differences: {np.sum(significant)}")
    print(f"Parameters identical: {np.sum(~significant)}\n")
    
    if np.sum(significant) > 0:
        print("SIGNIFICANT DIFFERENCES (>1% or >1e-4 absolute):")
        print("="*80)
        print(df[significant].to_string(index=False))
        print("\n")
    
    # Summary statistics by parameter type
    print("SUMMARY BY PARAMETER TYPE:")
    print("-"*80)
    
    for param_type in ['mass', 'mc', 'I']:
        mask = [param_type in name for name in param_names]
        if np.sum(mask) > 0:
            type_params1 = params1[mask]
            type_params2 = params2[mask]
            type_diff = diff[mask]
            type_rel_diff = rel_diff[mask]
            
            print(f"\n{param_type.upper()} parameters:")
            print(f"  Mean absolute diff: {np.mean(np.abs(type_diff)):.6e}")
            print(f"  Max absolute diff: {np.max(np.abs(type_diff)):.6e}")
            print(f"  Mean relative diff: {np.mean(np.abs(type_rel_diff[np.isfinite(type_rel_diff)])):.2f}%")
            print(f"  Max relative diff: {np.max(np.abs(type_rel_diff[np.isfinite(type_rel_diff)])):.2f}%")
    
    return df, significant

def visualize_parameter_differences(df, significant, name1, name2):
    """Create visualization of parameter differences"""
    df_sig = df[significant].copy()
    
    if len(df_sig) == 0:
        print("No significant differences to visualize")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Absolute differences
    colors = ['red' if abs(x) > 0.001 else 'orange' for x in df_sig['Absolute Diff']]
    axes[0].barh(range(len(df_sig)), df_sig['Absolute Diff'], color=colors, alpha=0.7)
    axes[0].set_yticks(range(len(df_sig)))
    axes[0].set_yticklabels(df_sig['Parameter'], fontsize=8)
    axes[0].set_xlabel('Absolute Difference')
    axes[0].set_title(f'Absolute Parameter Differences: {name2} - {name1}')
    axes[0].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # Plot 2: Relative differences (%)
    rel_diff_finite = df_sig['Relative Diff (%)'].copy()
    rel_diff_finite[~np.isfinite(rel_diff_finite)] = 0  # Handle inf values
    
    colors = ['red' if abs(x) > 10 else 'orange' for x in rel_diff_finite]
    axes[1].barh(range(len(df_sig)), rel_diff_finite, color=colors, alpha=0.7)
    axes[1].set_yticks(range(len(df_sig)))
    axes[1].set_yticklabels(df_sig['Parameter'], fontsize=8)
    axes[1].set_xlabel('Relative Difference (%)')
    axes[1].set_title(f'Relative Parameter Differences: ({name2} - {name1}) / {name1} * 100%')
    axes[1].axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.show()

# Load data and models
joint_data = process_robot_data("src/duatic_sysid/data", cutoff_freq=35)

model = pin.buildModelFromUrdf("src/duatic_sysid/urdf/dynaarm_standalone.urdf.old")
model_orig = pin.buildModelFromUrdf("src/duatic_sysid/urdf/dynaarm_standalone_orig.urdf")
data = model.createData()
data_orig = model_orig.createData()
model.gravity.linear = np.array([0.0, 0.0, -9.81])
model_orig.gravity.linear = np.array([0.0, 0.0, -9.81])

# Compare the two models
df_comparison, significant = compare_models(
    model, model_orig, 
    name1="Current URDF", 
    name2="Original URDF"
)

# Visualize differences
visualize_parameter_differences(df_comparison, significant, "Current", "Original")

# Save comparison to CSV
df_comparison.to_csv('model_comparison.csv', index=False)
print(f"\nComparison saved to 'model_comparison.csv'")

# # Now compare both models against actual data
# n_joints = model.nv
# Y_list = []
# tau_pred_list = []
# tau_pred_orig_list = []

# print(f"\n{'='*80}")
# print("COMPUTING PREDICTIONS FOR BOTH MODELS")
# print(f"{'='*80}\n")

# for i in range(len(joint_data["time"])):
#     q_i = joint_data["q"][i, :]
#     qd_i = joint_data["qd"][i, :]
#     qdd_i = joint_data["qdd"][i, :]
    
#     # Current model
#     Y = pin.computeJointTorqueRegressor(model, data, q_i, qd_i, qdd_i)
#     Y_list.append(Y)
#     tau_pred = pin.rnea(model, data, q_i, qd_i, qdd_i)
#     tau_pred_list.append(tau_pred)
    
#     # Original model
#     tau_pred_orig = pin.rnea(model_orig, data_orig, q_i, qd_i, qdd_i)
#     tau_pred_orig_list.append(tau_pred_orig)

# tau_predicted = np.array(tau_pred_list)
# tau_predicted_orig = np.array(tau_pred_orig_list)
# tau_actual = np.array(joint_data["tau"])
# Y_matrix = np.array(Y_list)

# # Calculate errors for both models
# error_current = tau_actual - tau_predicted
# error_orig = tau_actual - tau_predicted_orig

# rmse_current = np.sqrt(np.mean(error_current**2))
# rmse_orig = np.sqrt(np.mean(error_orig**2))
# rmse_per_joint_current = np.sqrt(np.mean(error_current**2, axis=0))
# rmse_per_joint_orig = np.sqrt(np.mean(error_orig**2, axis=0))

# print(f"\nMODEL PREDICTION ERRORS:")
# print("-"*80)
# print(f"Current URDF Overall RMSE: {rmse_current:.4f} Nm")
# print(f"Original URDF Overall RMSE: {rmse_orig:.4f} Nm")
# print(f"Improvement: {rmse_orig - rmse_current:.4f} Nm ({(rmse_orig-rmse_current)/rmse_orig*100:.2f}%)")

# print(f"\nPer-Joint RMSE:")
# for i in range(n_joints):
#     print(f"  Joint {i+1}: Current={rmse_per_joint_current[i]:.4f} Nm, "
#           f"Original={rmse_per_joint_orig[i]:.4f} Nm, "
#           f"Diff={rmse_per_joint_orig[i]-rmse_per_joint_current[i]:.4f} Nm")

# # Optimization (keep your existing code)
# nominal_params = get_urdf_parameters(model)[0]
# nominal_params_orig = get_urdf_parameters(model_orig)[0]
# n_params = len(nominal_params)

# bound_margin = 0.5
# delta = np.abs(nominal_params) * bound_margin
# min_delta = 1e-4
# delta = np.maximum(delta, min_delta)

# lower_bounds = nominal_params - delta
# upper_bounds = nominal_params + delta

# n_timesteps, n_joints, n_params = Y_matrix.shape
# X_stacked = Y_matrix.reshape(-1, n_params)
# Y_stacked = tau_actual.reshape(-1)

# result = lsq_linear(X_stacked, Y_stacked, bounds=(lower_bounds, upper_bounds), 
#                     method='trf', verbose=1)

# optimized_params = result.x
# tau_optimized = (Y_matrix @ optimized_params).reshape(-1, n_joints)
# error_opt = np.sqrt(2 * result.cost)
# rmse_opt = error_opt / np.sqrt(tau_actual.size)

# print(f"\n{'='*80}")
# print("OPTIMIZATION RESULTS")
# print(f"{'='*80}")
# print(f"\nOptimization status: {result.message}")
# print(f"Current URDF RMSE: {rmse_current:.4f} Nm")
# print(f"Original URDF RMSE: {rmse_orig:.4f} Nm")
# print(f"Optimized RMSE: {rmse_opt:.4f} Nm")
# print(f"Params at bounds: {np.sum(np.isclose(optimized_params, lower_bounds, atol=1e-6) | np.isclose(optimized_params, upper_bounds, atol=1e-6))}/{n_params}")

# # Enhanced plotting
# fig, axes = plt.subplots(n_joints, 1, figsize=(16, 2.5*n_joints))
# if n_joints == 1:
#     axes = [axes]

# for i in range(n_joints):
#     axes[i].plot(joint_data["time"], tau_actual[:, i], 
#                  label='Actual τ (filtered)', color='black', alpha=0.8, linewidth=1.5)
#     axes[i].plot(joint_data["time"], tau_predicted[:, i], 
#                  label=f'Current URDF (RMSE={rmse_per_joint_current[i]:.3f})', 
#                  alpha=0.7, linewidth=1.2, linestyle='--')
#     axes[i].plot(joint_data["time"], tau_predicted_orig[:, i], 
#                  label=f'Original URDF (RMSE={rmse_per_joint_orig[i]:.3f})', 
#                  alpha=0.7, linewidth=1.2, linestyle='--')
#     axes[i].plot(joint_data["time"], tau_optimized[:, i], 
#                  label=f'Optimized (RMSE={np.sqrt(np.mean((tau_actual[:, i] - tau_optimized[:, i])**2)):.3f})', 
#                  alpha=0.7, linewidth=1.2)
    
#     axes[i].set_ylabel(f'Joint {i+1} Torque (Nm)', fontsize=10)
#     axes[i].legend(loc='best', fontsize=9)
#     axes[i].grid(True, alpha=0.3)
#     axes[i].set_title(f'Joint {i+1} Torque Comparison', fontsize=11)

# axes[-1].set_xlabel('Time (s)', fontsize=10)
# plt.tight_layout()
# plt.show()

# # Error comparison plot
# fig, axes = plt.subplots(n_joints, 1, figsize=(16, 2.5*n_joints))
# if n_joints == 1:
#     axes = [axes]

# for i in range(n_joints):
#     axes[i].plot(joint_data["time"], error_current[:, i], 
#                  label='Current URDF Error', alpha=0.7, linewidth=1)
#     axes[i].plot(joint_data["time"], error_orig[:, i], 
#                  label='Original URDF Error', alpha=0.7, linewidth=1)
#     axes[i].plot(joint_data["time"], tau_actual[:, i] - tau_optimized[:, i], 
#                  label='Optimized Error', alpha=0.7, linewidth=1)
    
#     axes[i].axhline(y=0, color='black', linestyle='--', linewidth=0.8)
#     axes[i].set_ylabel(f'Joint {i+1} Error (Nm)', fontsize=10)
#     axes[i].legend(loc='best', fontsize=9)
#     axes[i].grid(True, alpha=0.3)
#     axes[i].set_title(f'Joint {i+1} Prediction Errors', fontsize=11)

# axes[-1].set_xlabel('Time (s)', fontsize=10)
# plt.tight_layout()
# plt.show()