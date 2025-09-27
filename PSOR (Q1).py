import numpy as np
import matplotlib.pyplot as plt

def PSOR(X, Y, W, max_iterations=50000, tolerance=1e-12, verbose=False):
    """
    Solves the Poisson equation using Projected Successive Over-Relaxation (PSOR)
    """
    pi = np.pi
    Lx = 3.0
    Ly = 1.0
    
    dx = Lx / X
    dy = Ly / Y
    
    # Cell-centered coordinates
    x_coords = np.linspace(dx/2, Lx - dx/2, X) 
    y_coords = np.linspace(dy/2, Ly - dy/2, Y) 
    #These parameters will be used in the gauus-seidel method
    dx2 = dx**2
    dy2 = dy**2
    denominator = 2 * (dx2 + dy2)
    Bx = dy2 / denominator
    By = dx2 / denominator
    Bs = dx2 * dy2 / denominator

    # Initializing the parameters
    T = np.zeros((X+2, Y+2)) 
    T_new = np.zeros_like(T)
    T_exact = np.zeros((X+2, Y+2)) 
    S_pde = np.zeros((X+2, Y+2))  

    log_L2_iter_history = []
    # Source term and exact solution are calculated
    # The calculation is row-wise
    for j in range(Y): 
        for i in range(X): 
            S_pde[i+1, j+1] = (2 - (pi**2/9)*(y_coords[j]**2 - y_coords[j])) * np.cos(pi * x_coords[i]/Lx)
            T_exact[i+1, j+1] = (y_coords[j]**2 - y_coords[j]) * np.cos(pi * x_coords[i]/Lx) + x_coords[i]
    #Initializing boundary conditions
    for j in range(Y):
        # Drichlet boundary condition for left side
        T_face_x0 = y_coords[j]**2 - y_coords[j]
        T[0, j+1] = 2 * T_face_x0 - T[1, j+1] 
        # Drichlet boundary condition for right side
        T_face_xL = -(y_coords[j]**2 - y_coords[j]) + Lx
        T[X+1, j+1] = 2 * T_face_xL - T[X, j+1] 

    for i in range(X):
        # Bottom boundary condition neumann
        deriv_y0 = -np.cos(pi * x_coords[i]/Lx)
        T[i+1, 0] = T[i+1, 1] - dy * deriv_y0 
        # Top boundary condition neumann
        deriv_yL = np.cos(pi * x_coords[i]/Lx)
        T[i+1, Y+1] = T[i+1, Y] + dy * deriv_yL 
    
    T_new = T.copy() 
    
    iteration = 0
    converged_this_run = False
    while iteration < max_iterations:
        T_old_iter = T_new.copy() 
        # Calculation of the Interior points, Implementation of Gauss-seidel method
        for j in range(1, Y+1): 
            for i in range(1, X+1): 
                T_gs = (Bx * (T_new[i+1, j] + T_new[i-1, j]) +
                        By * (T_new[i, j+1] + T_new[i, j-1]) -
                        Bs * S_pde[i,j])
                
                T_new[i, j] = T_old_iter[i,j] + W * (T_gs - T_old_iter[i,j])
        #Updating ghost cells
        for j_idx_loop in range(Y):
            T_face_x0 = y_coords[j_idx_loop]**2 - y_coords[j_idx_loop]
            T_new[0, j_idx_loop+1] = 2 * T_face_x0 - T_new[1, j_idx_loop+1]

            T_face_xL = -(y_coords[j_idx_loop]**2 - y_coords[j_idx_loop]) + Lx
            T_new[X+1, j_idx_loop+1] = 2 * T_face_xL - T_new[X, j_idx_loop+1]
        
        for i_idx_loop in range(X):
            deriv_y0 = -np.cos(pi * x_coords[i_idx_loop]/Lx)
            T_new[i_idx_loop+1, 0] = T_new[i_idx_loop+1, 1] - dy * deriv_y0
            
            deriv_yL = np.cos(pi * x_coords[i_idx_loop]/Lx)
            T_new[i_idx_loop+1, Y+1] = T_new[i_idx_loop+1, Y] + dy * deriv_yL
        # Calculations of the error
        diff_interior = T_new[1:X+1, 1:Y+1] - T_old_iter[1:X+1, 1:Y+1]
        L2_iter_norm = np.sqrt(np.sum(diff_interior**2) / (X * Y)) if (X*Y) > 0 else np.inf
        
        if L2_iter_norm < 1e-16: 
             log_L2_iter_history.append(-16.0) 
        else:
             log_L2_iter_history.append(np.log10(L2_iter_norm))
        # Showing the l2-norm every 500 iterations
        if verbose and iteration % 500 == 0 : 
            print(f"Iteration: {iteration}, L2 Iter Norm: {L2_iter_norm:.4e}, W: {W}")
        # Convergence criteria
        if L2_iter_norm < tolerance:
            if verbose: print(f"Converged in {iteration+1} iterations for W={W}.")
            converged_this_run = True
            break
        
        iteration += 1
    # Check if max_iterations was reached without convergence
    if not converged_this_run and iteration == max_iterations: 
        print(f"Warning: Max iterations ({max_iterations}) reached for W={W} without convergence to tolerance {tolerance:.1e}. "
              f"Final L2 iter norm: {L2_iter_norm:.4e}")
    # Error of exact with numercal values
    error_domain = T_new[1:X+1, 1:Y+1] - T_exact[1:X+1, 1:Y+1]
    L2_exact_error = np.sqrt(np.sum(error_domain**2) / (X * Y)) if (X*Y) > 0 else np.inf

    # Return cell-centered coordinates as well for plotting convenience
    return L2_exact_error, iteration +1 , log_L2_iter_history, T_new[1:X+1, 1:Y+1], x_coords, y_coords, converged_this_run


if __name__ == "__main__":
    
    ITERATIONS_FOR_STUDY = 90000 
    TOLERANCE_FOR_STUDY = 1e-12

    # --- Part 1: Grid Refinement Study ---
    print("--- Part 1: Grid Refinement Study ---")
    X_values = [30, 60, 120, 240] 
    Y_values = [X // 2 for X in X_values] 
    relaxation_W_grid_study = 1.8 
    log_dx_values = []
    log_L2_exact_errors = []
    
    print("Running PSOR for different grid sizes...")
    print("-----------------------------------------")
    for X_val, Y_val in zip(X_values, Y_values):
        dx_val = 3.0 / X_val 
        print(f"Grid: {X_val}x{Y_val}, dx: {dx_val:.4f}, W: {relaxation_W_grid_study}, Max Iter: {ITERATIONS_FOR_STUDY}, Tol: {TOLERANCE_FOR_STUDY:.1e}")
        
        L2_error, num_iters, _, _, _, _, converged = PSOR(X_val, Y_val, relaxation_W_grid_study, 
                                         max_iterations=ITERATIONS_FOR_STUDY, 
                                         tolerance=TOLERANCE_FOR_STUDY,
                                         verbose=False) 
        
        status = "Converged" if converged else "NOT Converged"
        print(f"L2 Exact Error: {L2_error:.4e}, Iterations: {num_iters} ({status})")
        print("-----------------------------------------")
        
        log_dx_values.append(np.log10(dx_val))
        if L2_error < 1e-16: 
            log_L2_exact_errors.append(-16.0)
        else:
            log_L2_exact_errors.append(np.log10(L2_error))

    plt.figure(figsize=(10, 7))
    plt.plot(log_dx_values, log_L2_exact_errors, 'o-', linewidth=2, markersize=8, label='PSOR Numerical Error')
    
    slope = np.nan
    if len(log_dx_values) >= 2:
        valid_indices = [i for i, err in enumerate(log_L2_exact_errors) if np.isfinite(err)]
        if len(valid_indices) >= 2:
            current_log_dx = np.array(log_dx_values)[valid_indices]
            current_log_err = np.array(log_L2_exact_errors)[valid_indices]
            slope, intercept = np.polyfit(current_log_dx, current_log_err, 1)
            plt.plot(current_log_dx, slope * current_log_dx + intercept, 'r--', 
                     label=f'Linear Fit: slope p = {slope:.2f}')
            print(f"\nEstimated order of accuracy (slope of log-log plot): {slope:.2f}")
        else:
            print("\nNot enough valid data points to fit a line for order of accuracy.")
    else:
        print("\nNot enough grid sizes to estimate order of accuracy.")

    plt.xlabel('$\log_{10}(\Delta x)$', fontsize=14)
    plt.ylabel('$\log_{10}(L_2 \mathrm{Exact Error})$', fontsize=14)
    plt.title(f'Convergence Analysis: PSOR Method (W={relaxation_W_grid_study})', fontsize=16)
    plt.grid(True, which="both", ls="-", alpha=0.7)
    plt.legend(fontsize=12)
    if np.isfinite(slope):
      plt.figtext(0.5, 0.01, f"Expected slope for 2nd order accuracy is 2.0. Calculated slope: {slope:.2f}", ha="center", fontsize=10)
    plt.show()

    # --- Part 2: Effect of Over-Relaxation Factor (omega) ---
    print("\n--- Part 2: Effect of Over-Relaxation Factor (omega) ---")
    X_omega_study = 120
    Y_omega_study = 60
    omega_values_part2 = [1.2, 1.35, 1.5, 1.65, 1.8] # Renamed to avoid conflict
    
    iterations_for_omega = {}

    plt.figure(figsize=(12, 8))
    print(f"\nStudying effect of omega for {X_omega_study}x{Y_omega_study} mesh.")
    print(f"Max Iterations: {ITERATIONS_FOR_STUDY}, Tolerance: {TOLERANCE_FOR_STUDY:.1e}")
    print("----------------------------------------------------")

    min_log_norm = 0 # To dynamically set y-axis lower bound for convergence plot

    for W_val in omega_values_part2:
        print(f"Running PSOR with W = {W_val:.2f}...")
        _, num_iters, log_L2_hist, _, _, _, converged = PSOR(X_omega_study, Y_omega_study, W_val,
                                            max_iterations=ITERATIONS_FOR_STUDY,
                                            tolerance=TOLERANCE_FOR_STUDY,
                                            verbose=False) 
        
        iterations_for_omega[W_val] = num_iters
        status = " (Converged)" if converged else f" (Max Iters Reached: {ITERATIONS_FOR_STUDY})"
        plt.plot(range(1, len(log_L2_hist) + 1), log_L2_hist, label=f'$\omega = {W_val:.2f}$ (Iters: {num_iters}{status})')
        if log_L2_hist: # Check if list is not empty
             min_log_norm = min(min_log_norm, min(log_L2_hist)) # Track minimum log norm for sensible plot limits
        print(f"W = {W_val:.2f} used {num_iters} iterations{status}.")
        print("----------------------------------------------------")

    plt.xlabel("Iteration Count", fontsize=14)
    plt.ylabel("$\log_{10}(\| \delta T_{ij} \|_2)$ (L2 Norm of Iterative Change)", fontsize=14)
    plt.title(f"Convergence History for Different $\omega$ Values ({X_omega_study}x{Y_omega_study} Mesh)", fontsize=16)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", ls="-", alpha=0.7)
    # Set ylim based on tolerance and observed min log norm
    plt.ylim(bottom=min(np.log10(TOLERANCE_FOR_STUDY) - 2, min_log_norm -1 if min_log_norm < -1 else -12) , top=max(0, min_log_norm +10 if min_log_norm < -10 else 2)) 
    plt.show()

    print("\n--- Summary: Number of Iterations vs. Omega (Part 2) ---")
    print("-------------------------------")
    print("| Omega (𝜔) | Iterations      |")
    print("|-------------|-----------------|")
    for W_val, iters in iterations_for_omega.items():
        print(f"| {W_val:<11.2f} | {iters:<15} |")
    print("-------------------------------")

    # --- Part 3: 2D Contour Plot of Temperature ---
    print("\n--- Part 3: 2D Contour Plot of Temperature ---")
    X_contour = 120
    Y_contour = 60
    W_contour = 1.8 # Using a good omega value, e.g., 1.8 or an optimal one if found

    print(f"Generating temperature contour plot for {X_contour}x{Y_contour} mesh with W = {W_contour:.2f}")
    _, _, _, Temp_data, x_c, y_c, converged = PSOR(X_contour, Y_contour, W_contour,
                                       max_iterations=ITERATIONS_FOR_STUDY,
                                       tolerance=TOLERANCE_FOR_STUDY,
                                       verbose=False)
    if converged:
        print(f"PSOR converged for contour plot data generation.")
        Xx_c, Yy_c = np.meshgrid(x_c, y_c) # x_c shape (X_contour,), y_c shape (Y_contour,)
                                           # Xx_c, Yy_c shape (Y_contour, X_contour)
                                           # Temp_data shape (X_contour, Y_contour) needs transpose for contourf
        
        plt.figure(figsize=(10, 4)) # Adjusted for domain aspect ratio Lx/Ly = 3/1
        contour = plt.contourf(Xx_c, Yy_c, Temp_data.T, levels=50, cmap='viridis')
        plt.colorbar(contour, label='Temperature (T)')
        plt.xlabel('x', fontsize=14)
        plt.ylabel('y', fontsize=14)
        plt.title(f'Temperature Distribution ($T(x,y)$) for {X_contour}x{Y_contour} Mesh (W={W_contour:.2f})', fontsize=16)
        plt.axis('scaled') # Ensures aspect ratio is physical if dx=dy, or helps visualize domain shape
        plt.show()
    else:
        print(f"PSOR did NOT converge for contour plot data generation. Skipping plot.")


    # --- Part 4: Finding Practical Upper Bound of Over-Relaxation Factor (omega_max) ---
    print("\n--- Part 4: Finding Practical Upper Bound of Omega (omega_max) ---")
    X_wmax_study = 120
    Y_wmax_study = 60
    
    # Test omega values from 1.80 up to 1.99 with a step of 0.01
    omega_candidates = [round(w, 2) for w in np.arange(1.80, 2.00, 0.01)]
    
    print(f"\nSearching for omega_max for {X_wmax_study}x{Y_wmax_study} mesh.")
    print(f"Max Iterations: {ITERATIONS_FOR_STUDY}, Tolerance: {TOLERANCE_FOR_STUDY:.1e}")
    print("Omega candidates:", omega_candidates)
    print("----------------------------------------------------")

    converged_omegas_iterations = {} # Store omega and iterations if converged
    
    for w_test in omega_candidates:
        print(f"Testing W = {w_test:.2f}...")
        _, num_iters_w, _, _, _, _, converged_w_test = PSOR(X_wmax_study, Y_wmax_study, w_test,
                                                       max_iterations=ITERATIONS_FOR_STUDY,
                                                       tolerance=TOLERANCE_FOR_STUDY,
                                                       verbose=False) # Keep verbose False for this search
        
        if converged_w_test:
            print(f"  W = {w_test:.2f} CONVERGED in {num_iters_w} iterations.")
            converged_omegas_iterations[w_test] = num_iters_w
        else:
            print(f"  W = {w_test:.2f} DID NOT CONVERGE within {ITERATIONS_FOR_STUDY} iterations (reached {num_iters_w-1} actual iterations).")
            # If one omega diverges, subsequent higher ones are very likely to diverge too for SOR.
            # However, to strictly find the largest that *does* converge in the list, we test all.
        print("----------------------------------------------------")
        
    omega_max_found = np.nan
    if converged_omegas_iterations:
        # Find the largest omega that converged
        omega_max_found = max(converged_omegas_iterations.keys())
        print(f"\nPractically determined omega_max (up to 2 decimal places) for convergence: {omega_max_found:.2f}")
        print(f"   (Converged in {converged_omegas_iterations[omega_max_found]} iterations with this omega_max)")
    else:
        print("\nNo omega values in the tested range led to convergence.")

    if np.isfinite(omega_max_found):
        difference_from_theoretical = 2.00 - omega_max_found
        print(f"This determined omega_max ({omega_max_found:.2f}) is {difference_from_theoretical:.2f} away from the theoretical upper limit of 2.00.")
    else:
        print("Could not determine a practical omega_max from the tested range.")
    print("----------------------------------------------------")