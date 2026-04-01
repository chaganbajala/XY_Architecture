import numpy as np
import jax
import jax.numpy as jnp
import time
import pickle

import sys
sys.path.append('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')

network_module=fm.Square_Lattice

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

# Define types of network in experiments

class unbiased_sq(fm.Square_Lattice):
    
    def params_derivative(self, y, network_params):
        params_diff = super().params_derivative(y, network_params)
        return params_diff[0], 0.*params_diff[1]
    
class reg_unbiased_sq(rm.Square_Lattice):
    
    def params_derivative(self, y, network_params):
        params_diff = super().params_derivative(y, network_params)
        return params_diff[0], 0.*params_diff[1]
    
# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

# Functions to get network
def get_ladder(N_row, N_col, N_input, network_module=None):
    
    lattice_shape = [N_row, N_col]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([jnp.arange(N_input), jnp.zeros(N_input)], dtype=jnp.int32).T
    output_index = jnp.asarray([jnp.arange(N_input), N-1+jnp.zeros(N_input)], dtype=jnp.int32).T
    lattice_structure = N, input_index, output_index, lattice_shape

    #nn = rm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    nn = network_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn, nn.__class__.__name__ + '{0}x{1}_I={2}'.format(N_row, N_col, N_input)

# The function to generate inputs
def generate_inputs(nn:fm.Network, N_data, seed=0):
    rng = jax.random.PRNGKey(seed)
    N = nn.network_structure[0]
    N_input = nn.network_structure[1].shape[0]
    y = jax.random.uniform(rng, shape=(N_data, N_input), minval=-jnp.pi, maxval=jnp.pi)
    return y

