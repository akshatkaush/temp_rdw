from __future__ import absolute_import
from clawpack import riemann
from clawpack import pyclaw
import numpy as np
import scipy.io as sio
import os

def step_Euler(solver,state,dt):
    # ODE solved explicitly with 2-stage, 2nd-order Runge-Kutta method.
    dt2 = dt/2.
    q = state.q

    # Reaction rate parameters:
    h = state.problem_data['h'] # heat release coefficient for u equation
    k = state.problem_data['k'] # reaction coefficient for lambda equation
    uc = state.problem_data['uc'] # activation temperature
    nu1 = state.problem_data['nu1'] # viscosity for u
    nu2 = state.problem_data['nu2'] # viscosity for lambda
    epsilon = state.problem_data['epsilon'] # loss coefficient
    a = state.problem_data['a'] # activation energy
    s = state.problem_data['s'] # injector stiffness / refill time constant 
    ut = state.problem_data['ut']# "injection pressure"
    r = state.problem_data['r'] # injector activation steepness

    # Define gradient:
    Z = state.aux[0,:]
    dx = (state.grid.upper[0]-state.grid.lower[0])/state.grid.num_cells[0]
    
    # Reaction rate term: g*(1-λ)*exp((u-uc)/a)
    # Note: g is absorbed into h and k coefficients
    rr_u = (1.0 - Z)*np.exp((q[0,:] - uc)/a)  # for u equation
    rr_lambda = (1.0 - Z)*np.exp((q[0,:] - uc)/a)  # for lambda equation
    
    # Injection/refill term
    beta = (s*ut*Z)/(1.0+np.exp(r*(q[0,:] - ut)))
    
    # Loss term: -epsilon*u^2
    loss = -epsilon*(q[0,:]**2)

    # Get 1st stage quantities:
    qstar = q[0,:] + dt2*(nu1*uxx(q[0,:],dx) + ux(q[0,:],dx) + h*rr_u + loss)
    ZStar = Z + dt2*(nu2*uxx(Z,dx) + k*rr_lambda - beta)

    # Update for 2nd stage:
    rr_u = (1.0 - ZStar)*np.exp((qstar - uc)/a)
    rr_lambda = (1.0 - ZStar)*np.exp((qstar - uc)/a)
    beta = (s*ut*ZStar)/(1.0+np.exp(r*(qstar - ut)))
    loss = -epsilon*(qstar**2)

    # Final update:
    q[0,:] = q[0,:] + dt*(nu1*uxx(qstar,dx) + ux(qstar,dx) + h*rr_u + loss)
    state.aux[0,:] = Z + dt*(nu2*uxx(ZStar,dx) + k*rr_lambda - beta)
    state.aux[1,:] = beta  # Track injection term

def ux(u,dx):
    # First spatial derivative using periodic boundary conditions
    uuu = np.concatenate((u,u,u))
    qx = np.gradient(uuu,dx)
    l = len(u)
    return qx[l:2*l]

def uxx(u,dx):
    # This function takes the second spatial derivative of the periodic argument using numpy's built-in gradient function.
    # Concatenate the array pre- and post- array:
    uuu = np.concatenate((u,u,u))
    
    # Compute the second spatial derivative:
    qx = np.gradient(uuu,dx)                     
    qxx = np.gradient(qx,dx)
    
    # We only want the middle portion:
    l = len(u)
    
    return qxx[l:2*l]

def run_simulation(
    initial_condition_type='mp_rdw',
    tfinal=100.0,
    num_output_times=5000,
    output_filename='simulation_data.mat',
    output_dir='RDW_dataset',
    mask_start_time=0.0,
    L=2.0*np.pi,
    mx=500,
    s=3.5,
    h=1.0,
    k=1.0,  # Added separate coefficient for lambda equation
    ut=0.745,
    uc=1.1,
    nu1=0.0075,
    nu2=0.0075,
    epsilon=0.15,  # Renamed from 'e' to be clearer
    a=0.30,
    r=5.0
    ):

    ## Specify Riemann Solver and instantiate solver object:
    solver = pyclaw.ClawSolver1D(riemann.burgers_1D_py.burgers_1D)
    solver.limiters = pyclaw.limiters.tvd.vanleer
    solver.kernel_language = 'Python'

    # Set up boundary conditions and CFL:
    solver.step_source = step_Euler
    solver.bc_lower[0] = pyclaw.BC.periodic
    solver.bc_upper[0] = pyclaw.BC.periodic
    solver.aux_bc_lower[0]=pyclaw.BC.extrap
    solver.aux_bc_upper[0]=pyclaw.BC.extrap
    solver.max_steps = 100000
    solver.cfl_desired = 0.1

    # Specify domain and fields:
    x = pyclaw.Dimension(0.0, L, mx, name='x')
    domain = pyclaw.Domain(x)
    state = pyclaw.State(domain, num_eqn=1, num_aux=2)
    xc = state.grid.x.centers

    # Set initial conditions based on type:
    if initial_condition_type == 'nucleation':
        # One sech pulse
        state.q[0,:] = 1.5*((1.0/np.cosh(1.0*(xc-1.0)))**10.0)
        # Initial reactant concentration:
        state.aux[0,:] = 0.0 * state.q[0,:] # Reactant concentration (lambda)
    elif initial_condition_type == 'annihilation':
        # Two sech pulses
        state.q[0,:] = 1.0 + 1.5*((1.0/np.cosh(1.0*(xc-1.0)))**10.0 + (1.0/np.cosh(1.0*(xc-3.0)))**10.0)
        # Initial reactant concentration:
        state.aux[0,:] = 0.0 * state.q[0,:] # Reactant concentration (lambda)
    elif initial_condition_type == 'mp_rdw':
        state.q[0,:] = 1.5*((1.0/np.cosh(1.0*(xc-1.0)))**20.0)
        # Initial reactant concentration:
        state.aux[0,:] = 0.5 + 0.0 * state.q[0,:] # Reactant concentration (lambda)
    
    # Zero energy flux to start tracker:
    state.aux[1,:] = 0.0 * state.aux[0,:]

    # Set model constants from function arguments
    state.problem_data['efix'] = True
    state.problem_data['L'] = L
    state.problem_data['s'] = s
    state.problem_data['h'] = h
    state.problem_data['k'] = k  # Added k parameter
    state.problem_data['ut'] = ut
    state.problem_data['uc'] = uc
    state.problem_data['nu1'] = nu1
    state.problem_data['nu2'] = nu2
    state.problem_data['epsilon'] = epsilon 
    state.problem_data['a'] = a
    state.problem_data['r'] = r

    # Set up PyClaw controller:
    claw = pyclaw.Controller()
    claw.tfinal = tfinal
    claw.solution = pyclaw.Solution(state, domain)
    claw.solver = solver
    claw.num_output_times = num_output_times
    claw.output_format = None
    claw.keep_copy = True
    claw.write_aux_always = True

    print("Running PyClaw simulation")
    claw.run()
    print("Processing and saving data")
    u = np.empty((mx, claw.num_output_times + 1))
    z = np.empty((mx, claw.num_output_times + 1))
    
    for j in range(len(claw.frames)):
        u[:,j] = claw.frames[j].q
        z[:,j] = claw.frames[j].aux[0,:]

    t = np.linspace(0, claw.tfinal, claw.num_output_times + 1)
    
    # Apply time mask
    mask = np.nonzero(t > mask_start_time)[0]
    t = t[mask]
    u = u[:, mask]
    z = z[:, mask]

    # Create data dictionary for saving
    data = {
        "u": u, "z": z, 'x': xc, 't': t,
        "h": state.problem_data['h'], 
        "k": state.problem_data['k'],
        "L": L,
        "s": state.problem_data['s'], 
        'nu1': state.problem_data['nu1'],
        'nu2': state.problem_data['nu2'],
        'epsilon': state.problem_data['epsilon']
    }

    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Save to .mat file
    full_output_path = os.path.join(output_dir, output_filename)
    sio.savemat(full_output_path, data)
    print(f"Data successfully saved to {full_output_path}")
    print("-" * 50)