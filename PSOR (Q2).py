import numpy as np
import math
import matplotlib.pyplot as plt 

def PSOR_Laplace_Robin(Nx, Ny, Lx=3.0, Ly=1.0, K_therm=260.0, omega=1.8, tol=1e-12, max_iter=100000, verbose=False):
    """
    Solves Laplace's equation using PSOR with mixed Dirichlet and Robin boundary conditions. using FDM method.
    """
    dx = Lx / (Nx-1)
    dy = Ly / (Ny-1)

    beta_x = dy**2 / (2 * (dx**2 + dy**2))
    beta_y = dx**2 / (2 * (dx**2 + dy**2))
    # Parameters used for boundary conditions
    h_L = 40.0
    T_inf_L = 70.0
    h_U = 80.0
    T_inf_U = 0.0
    T_bottom = 50.0
 
    T = np.zeros((Ny, Nx))
    y_coords = np.linspace(0, Ly, Ny)

    T[0, :] = T_bottom
    T[:, Nx - 1] = 50 + 20 * y_coords

    T_old = np.zeros_like(T) 

    iter_count = 0
    converged = False

    while not converged and iter_count < max_iter:
        T_old[:, :] = T[:, :]
        # Robin boundary conditions and interior points calculation
        for j in range(1, Ny):
            for i in range(Nx - 1):
                if j < Ny - 1:
                    T_north_val = T_old[j + 1, i]
                else: # Top Robin boundary (j == Ny - 1)
                    T_ghost_N = T[j - 1, i] + (2 * dy * h_U / K_therm) * (T_inf_U-T_old[j, i])
                    T_north_val = T_ghost_N

                if i > 0:
                    T_west_val = T[j, i - 1]
                else: # Left Robin boundary (i == 0)
                    T_ghost_W = T_old[j, 1] + (2 * dx * h_L / K_therm) * (T_inf_L - T_old[j, i])
                    T_west_val = T_ghost_W

                T_east_val = T_old[j, i + 1]
                T_south_val = T[j - 1, i]

                T_star = beta_x * (T_east_val + T_west_val) + \
                         beta_y * (T_north_val + T_south_val)
                T[j, i] = (1 - omega) * T_old[j, i] + omega * T_star
        # Calculation of the error
        error_matrix = T[1:Ny, 0:Nx-1] - T_old[1:Ny, 0:Nx-1]
        L2_norm_change = np.sqrt(np.sum(error_matrix**2))
        num_updated_points = (Ny - 1) * (Nx - 1)

        if num_updated_points > 0:
            error = L2_norm_change / np.sqrt(num_updated_points)
        else:
            error = 0.0

        if error < tol:
            converged = True
        iter_count += 1
        
        if verbose and (iter_count % 5000 == 0 or converged):
             print(f"Iter: {iter_count}, L2 Err: {error:.2e}{' (Converged)' if converged else ''}")

    if verbose and not converged:
        print(f"Warning: Did not converge after {max_iter} iterations for {Nx}x{Ny} grid. Last error: {error:.2e}")
    elif verbose and converged:
        print(f"Converged for {Nx}x{Ny} grid in {iter_count} iterations.")

    return T, iter_count, converged

def get_temp_at_center(T_solution, Nx, Ny):
    """
    Calculates temperature at the geometric center (Lx/2, Ly/2)
    using interpolation if necessary.
    T_solution is (Ny, Nx)
    """
    # Fractional indices for the center point
    i_float = (Nx - 1) / 2.0
    j_float = (Ny - 1) / 2.0

    
    if abs(i_float - round(i_float)) < 1e-9: # Nx is odd, i_float is integer
        ix = int(round(i_float))
        get_x_interp_val = lambda T_row_slice: T_row_slice[ix]
    else: 
        ix1 = int(math.floor(i_float))
        ix2 = int(math.ceil(i_float))
        if not (0 <= ix1 < Nx and 0 <= ix2 < Nx): # Should not happen for center
             raise ValueError(f"X indices {ix1}, {ix2} out of bounds for Nx={Nx}")
        get_x_interp_val = lambda T_row_slice: (T_row_slice[ix1] + T_row_slice[ix2]) / 2.0

    
    if abs(j_float - round(j_float)) < 1e-9: # Ny is odd, j_float is integer
        jy = int(round(j_float))
        center_temp = get_x_interp_val(T_solution[jy, :])
    else: # Ny is even, j_float is k.5
        jy1 = int(math.floor(j_float))
        jy2 = int(math.ceil(j_float))
        if not (0 <= jy1 < Ny and 0 <= jy2 < Ny): 
             raise ValueError(f"Y indices {jy1}, {jy2} out of bounds for Ny={Ny}")

        val_at_jy1 = get_x_interp_val(T_solution[jy1, :])
        val_at_jy2 = get_x_interp_val(T_solution[jy2, :])
        center_temp = (val_at_jy1 + val_at_jy2) / 2.0

    return center_temp

def plot_temperature_contour(T_solution, Nx, Ny, Lx, Ly, title="Temperature Distribution"):
    """
    Plots the 2D temperature contour.
    T_solution is (Ny, Nx)
    """
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y)

    plt.figure(figsize=(10, (Ly/Lx)*10 if Lx > 0 else 5)) # Adjust figure size based on domain aspect ratio
    contour = plt.contourf(X, Y, T_solution, levels=50, cmap='jet') # Filled contour
    plt.colorbar(contour, label='Temperature (°C)')
    plt.title(title)
    plt.xlabel("X-coordinate (m)")
    plt.ylabel("Y-coordinate (m)")
    plt.gca().set_aspect('equal', adjustable='box') # Ensure aspect ratio is equal
    plt.show()

if __name__ == '__main__':
    domain_Lx = 3.0
    domain_Ly = 1.0
    target_x = 1.5
    target_y = 0.5

    # Mesh configurations (Nx, Ny)
    meshes = [
        (30, 15),
        (60, 30),
        (120, 60),
        (240, 120)
    ]

    temperatures_at_center = []
    T_solution_finest = None # To store the solution of the finest mesh for plotting

    print(f"Calculating temperature at ({target_x}, {target_y}) for various meshes...\n")

    for i, (Nx, Ny) in enumerate(meshes):
        print(f"Mesh {i+1}: ({Nx}x{Ny})")
        # Using a stringent tolerance for accurate Richardson Extrapolation
        # Set verbose=True to see iteration details
        T_solution, iters, converged_status = PSOR_Laplace_Robin(Nx, Ny, Lx=domain_Lx, Ly=domain_Ly, tol=1e-12, verbose=False)

        if not converged_status:
            print(f"WARNING: Mesh {Nx}x{Ny} did not converge to the desired tolerance after {iters} iterations!")
            
        else:
            print(f"Converged in {iters} iterations.")

        temp_center = get_temp_at_center(T_solution, Nx, Ny)
        temperatures_at_center.append(temp_center)
        print(f"T({target_x}, {target_y}) for mesh {Nx}x{Ny} = {temp_center:.8f}\n")

        if i == len(meshes) - 1: 
            T_solution_finest = T_solution
            Nx_finest, Ny_finest = Nx, Ny


    print("-" * 50)
    print("Results Summary:")
    print(f"Temperatures at ({target_x}, {target_y}):")
    for i, temp in enumerate(temperatures_at_center):
        print(f"Mesh {i+1} ({meshes[i][0]}x{meshes[i][1]}): T = {temp:.8f}")

    print("-" * 50)
    print("Order of Accuracy (p) Calculation:")

    if len(temperatures_at_center) >= 3:
        T_M1 = temperatures_at_center[0] # Coarsest
        T_M2 = temperatures_at_center[1]
        T_M3 = temperatures_at_center[2]

        # Check for non-monotonic convergence or zero differences, which can cause issues with log
        diff_21 = T_M2 - T_M1
        diff_32 = T_M3 - T_M2

        if abs(diff_21) < 1e-15 or abs(diff_32) < 1e-15 or (diff_32 / diff_21) <= 0 :
             print("Could not calculate p_123 due to small differences or non-monotonic behavior.")
             p_123 = float('nan')
        else:
            p_123 = math.log(diff_32 / diff_21) / math.log(2) # Refinement ratio r=2
            print(f"Order of accuracy p (using meshes 1, 2, 3) = {p_123:.4f}")
    else:
        print("Not enough mesh solutions to calculate p_123.")
        p_123 = float('nan')

    if len(temperatures_at_center) >= 4:
        T_M2 = temperatures_at_center[1]
        T_M3 = temperatures_at_center[2]
        T_M4 = temperatures_at_center[3] 

        diff_32 = T_M3 - T_M2
        diff_43 = T_M4 - T_M3

        p_to_use_for_extrapolation = float('nan')

        if abs(diff_32) < 1e-15 or abs(diff_43) < 1e-15 or (diff_43 / diff_32) <= 0:
             print("Could not calculate p_234 due to small differences or non-monotonic behavior.")
             p_234 = float('nan')
        else:
            p_234 = math.log(diff_43 / diff_32) / math.log(2) # Refinement ratio r=2
            print(f"Order of accuracy p (using meshes 2, 3, 4) = {p_234:.4f}")
            p_to_use_for_extrapolation = p_234

        print("-" * 50)
        print("Estimated Exact Temperature (Richardson Extrapolation):")

        if not math.isnan(p_to_use_for_extrapolation) and (2**p_to_use_for_extrapolation - 1) != 0:
            
            T_extrapolated = T_M4 + (T_M4 - T_M3) / (2**p_to_use_for_extrapolation - 1)
            print(f"Estimated exact T({target_x}, {target_y}) (using p={p_to_use_for_extrapolation:.4f}) = {T_extrapolated:.8f}")
        else:
            print("Cannot perform Richardson Extrapolation as p is NaN or r^p-1 is zero.")

        
        if abs(p_to_use_for_extrapolation - 2.0) < 0.5 or math.isnan(p_to_use_for_extrapolation) : 
            T_extrapolated_p2 = (4 * T_M4 - T_M3) / 3.0 
            print(f"Estimated exact T({target_x}, {target_y}) (assuming p=2) = {T_extrapolated_p2:.8f}")

    else:
        print("Not enough mesh solutions (need at least 4) to calculate p_234 or perform full extrapolation.")

    # Plot the temperature contour for the finest mesh
    if T_solution_finest is not None:
        print("-" * 50)
        print(f"Plotting temperature distribution for the finest mesh ({Nx_finest}x{Ny_finest})...")
        plot_temperature_contour(T_solution_finest, Nx_finest, Ny_finest, domain_Lx, domain_Ly,
                                 title=f"Temperature Distribution ({Nx_finest}x{Ny_finest} mesh)")