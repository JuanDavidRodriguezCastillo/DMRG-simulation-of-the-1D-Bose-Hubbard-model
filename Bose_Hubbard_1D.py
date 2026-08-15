import os
import multiprocessing
#This prevents TeNPy from taking all the computational resources when performing pararell computations
os.environ['OMP_NUM_THREADS']   = '1'
os.environ['MKL_NUM_THREADS']   = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS']  = '1'

import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import tenpy
from tenpy.algorithms import dmrg
from tenpy.networks.mps import InitialStateBuilder
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.site import BosonSite
from tenpy.models.lattice import Chain

# INITIAL STATE CONSTRUCTOR

class BoseHubbardStateBuilder(InitialStateBuilder):
    def __init__(self, lat, options=None):
        if options is None:
            options = {}
        super().__init__(lat, options)

    def filling(self):
        L = self.lattice.Ls[0]
        N_total=self.options.get('Nb',0)
        # Start with an empty lattice
        product_state = [['vac'] for _ in range(L)]

        pbo = N_total

        # Loop starting from index 0 up to L-1
        for ii in range(L):
            if pbo >= 3:
                product_state[ii] = ['3']
                pbo -= 3
            elif pbo == 2:
                product_state[ii] = ['2']
                pbo -= 2
            elif pbo == 1:
                product_state[ii] = ['1']
                pbo -= 1
            elif pbo == 0:
                product_state[ii] = ['vac']

        print(f"Initial state (N={N_total}):", product_state)
        return self.lat_product_state(product_state)
# HAMILTONIAN AND SITE
class BoseHubbardHamiltonian(CouplingMPOModel):
   # Define geometry and local hilbert space
    def init_sites(self, model_params):
        return BosonSite(Nmax=3, conserve='N')

    def init_lattice(self, model_params):
       # Lattice parameters
        L = model_params.get('L', 2)  # Lenght of chain
        bc = model_params.get('bc', 'open') # Boundary conditions
        site = self.init_sites(model_params)
        return Chain(L, site, bc=bc)

    def init_terms(self, model_params):
        t = model_params.get('t', 1.)
        U = model_params.get('U', 0.)
        V = model_params.get('V', 0.)
         #H=-t\sum_{\langle i,j\rangle}\left(\hat{b}_i^\dagger\hat{b}_j+\hat{b}_j^\dagger\hat{b}_i\right)+\frac{U}{2}\sum_i\hat{n}_i(\hat{n}_i-1)+V\sum_{\langle i,j\rangle}\hat{n}_i\hat{n}_j
        self.add_coupling(-t, 0, 'Bd', 0, 'B', [1], plus_hc=True)
        self.add_onsite(U/2., 0, 'NN')
        self.add_onsite(-U/2., 0, 'N')
        self.add_coupling(V, 0, 'N', 0, 'N', [1])


# BASE PARAMETERS
model_params = {'L': 4, 't': 1., 'V': 0., 'bc': 'open'}

#Its better to work directly in the canonical ensemble becasuse the U(1) symmetry (Nb=constant) can be used to speed up DMRG!
#mu can be easly calculated as E(N)-E(N-1)

def run_sim(L=4, Nb=2, t=1.0, U=0.0, V=0.0, chi_max=200, max_sweeps=30, mixer=True):
    sim_params = deepcopy(model_params)
    sim_params['L'] = L
    sim_params['t'] = t
    sim_params['V'] = V
    sim_params['U'] = U

    model = BoseHubbardHamiltonian(sim_params)
    builder = BoseHubbardStateBuilder(model.lat, options={'Nb': Nb})
    psi_init = builder.filling()

    dmrg_params = {
        'chi_list': {0: 20, 4: 40, 8: 80, 12: 150, 16: chi_max},
        'trunc_params': {'trunc_cut': 1e-8, 'svd_min': 1e-12},
        'min_sweeps': 5,
        'max_sweeps': max_sweeps,
        'mixer': mixer,
        'max_E_err': 1e-8,
        'max_S_err': 1e-5
    }

    engine = dmrg.TwoSiteDMRGEngine(psi_init, model, dmrg_params)
    E, psi = engine.run()

    return {'psi': psi, 'energy': E, 'model': model}


# --- PARALLEL WRAPPER ---
def calculate_energy(n):
    """
    Wrapper function for multiprocessing. 
    Returns only 'n' and 'energy' because TeNPy MPS/Model objects 
    are often unpicklable across process boundaries.
    """
    print(f"Starting simulation for Nb = {n}...")
    # Use global parameters defined in __main__
    res = run_sim(L=L_system, Nb=n, t=t_param, U=U_param, V=V_param, chi_max=300, max_sweeps=30)
    print(f"Finished Nb = {n} | Energy = {res['energy']}")
    return res['energy']


if __name__ == '__main__':
    print('Started ')
    
    # Global definitions so worker processes can access them
    global L_system, t_param, U_param, V_param
    L_system = 20
    Nb_f = 2 * L_system
    t_param = 1.0
    U_param = 10.0
    V_param = .0
    
    N_list = list(range(Nb_f))
    
    # Determine how many cores to use (Leave 1-2 free if on a personal laptop, 
    # or use all if running on an HPC Slurm cluster)
    num_cores = multiprocessing.cpu_count()
    print(f"Distributing {Nb_f} tasks across {num_cores} CPU cores...")

    # Run simulations in parallel
    with ProcessPoolExecutor(max_workers=num_cores) as executor:
        # map guarantees that the results are returned in the exact order of N_list
        energies = list(executor.map(calculate_energy, N_list))
        
    E = np.array(energies)
    
    # Calculate Chemical Potential (mu) and Density (rho)
    # Fixed slicing logic: mu has length Nb_f - 1
    mu = E[1:Nb_f] - E[0:Nb_f-1]
    rho = np.array(N_list)[:-1] / L_system 
    
    print("Simulations complete. Plotting...")
    plt.plot(mu, rho, marker='o', markersize=3)
    plt.xlabel(r'$\mu$')
    plt.ylabel(r' $\rho$')
    
    plt.grid(True)
    plt.show()