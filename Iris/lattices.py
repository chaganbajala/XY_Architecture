import jax
import jax.numpy as jnp

import numpy as np
import diffrax

import time
import os
import sys

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import grad
sys.path.remove("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")

import jax.numpy as jnp
from functools import partial

def gaussian_field(variance, shape, seed=0):
    rng = jax.random.PRNGKey(seed)
    keyx, keyy = jax.random.split(rng)
    F_x = variance * jax.random.normal(keyx, shape = shape)
    F_y = variance * jax.random.normal(keyy, shape = shape)
    return jnp.asarray([jnp.linalg.norm(jnp.asarray([F_x, F_y]), axis=0), jnp.angle(F_x + 1j * F_y)])

class P3N_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[0,2],[2,0]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_left = self.m_coup(y, jnp.roll(y,shift=[0,-1], axis=(0,1)))[:, 0:N_col-1]
        coupling_up = self.m_coup(y, jnp.roll(y,shift=[-1,0], axis=(0,1)))[0:N_row-1, :]
        coupling_left2 = self.m_coup(y, jnp.roll(y,shift=[0,-2], axis=(0,1)))[:, 0:N_col-2]
        coupling_up2 = self.m_coup(y, jnp.roll(y,shift=[-2,0], axis=(0,1)))[0:N_row-2, :]
        return coupling_left, coupling_up, coupling_left2, coupling_up2
    
class NNN_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[1,1],[1,-1]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_left = self.m_coup(y, jnp.roll(y,shift=[0,-1], axis=(0,1)))[:, 0:N_col-1]
        coupling_up = self.m_coup(y, jnp.roll(y,shift=[-1,0], axis=(0,1)))[0:N_row-1, :]
        coupling_rd = self.m_coup(y, jnp.roll(y,shift=[-1,-1], axis=(0,1)))[0:N_col-1, 0:N_col-1]
        coupling_ld = self.m_coup(y, jnp.roll(y,shift=[-1,1], axis=(0,1)))[0:N_row-1, 1:N_col]
        return coupling_left, coupling_up, coupling_rd, coupling_ld
    
class NNNN_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[1,1],[1,-1],[0,2],[2,0]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_left = self.m_coup(y, jnp.roll(y,shift=[0,-1], axis=(0,1)))[:, 0:N_col-1]
        coupling_up = self.m_coup(y, jnp.roll(y,shift=[-1,0], axis=(0,1)))[0:N_row-1, :]
        coupling_rd = self.m_coup(y, jnp.roll(y,shift=[-1,-1], axis=(0,1)))[0:N_col-1, 0:N_col-1]
        coupling_ld = self.m_coup(y, jnp.roll(y,shift=[-1,1], axis=(0,1)))[0:N_row-1, 1:N_col]
        coupling_left2 = self.m_coup(y, jnp.roll(y,shift=[0,-2], axis=(0,1)))[:, 0:N_col-2]
        coupling_up2 = self.m_coup(y, jnp.roll(y,shift=[-2,0], axis=(0,1)))[0:N_row-2, :]
        return coupling_left, coupling_up, coupling_rd, coupling_ld, coupling_left2, coupling_up2
    
    
    
class Skip_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[2,0],[0,2]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_left2 = self.m_coup(y, jnp.roll(y,shift=[0,-2], axis=(0,1)))[:, 0:N_col-2]
        coupling_up2 = self.m_coup(y, jnp.roll(y,shift=[-2,0], axis=(0,1)))[0:N_row-2, :]
        return coupling_left2, coupling_up2
    
class Cross_Skip_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[2,0],[0,2]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_rd = self.m_coup(y, jnp.roll(y,shift=[-1,-1], axis=(0,1)))[0:N_col-1, 0:N_col-1]
        coupling_ld = self.m_coup(y, jnp.roll(y,shift=[-1,1], axis=(0,1)))[0:N_row-1, 1:N_col]
        coupling_left2 = self.m_coup(y, jnp.roll(y,shift=[0,-2], axis=(0,1)))[:, 0:N_col-2]
        coupling_up2 = self.m_coup(y, jnp.roll(y,shift=[-2,0], axis=(0,1)))[0:N_row-2, :]
        return coupling_rd, coupling_ld, coupling_left2, coupling_up2
