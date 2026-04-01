# %%
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

import time
import pickle

# %%
import sys
sys.path.append('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')


# %% [markdown]
# # This test the training performance of triangular lattices with different sizes.

# %%
def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

# %%


# %%
# Define Data
input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)


# %%

# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

def get_tl22():
    '''
    Structure = 
    
    o---I
    | \ |
    I---O
    '''
    lattice_shape = [2,2]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[1,0], [0,1]])
    output_index = jnp.asarray([[1,1]])
    lattice_structure = N, input_index, output_index, lattice_shape

    tlnn = fm.Triangular_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn, 'tl22'

def get_tl33_E():
    '''
    Structure = 
    
    o---I---o
    | \ | \ |
    I---O---o
    | \ | \ |
    o---o---o
    '''
    
    lattice_shape = [3,3]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[1,0], [0,1]])
    output_index = jnp.asarray([[1,1]])
    lattice_structure = N, input_index, output_index, lattice_shape

    tlnn = fm.Triangular_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn, 'tl33E'

def get_tl33():
    '''
    Structure = 
    
    o---o---I
    | \ | \ |
    o---o---o
    | \ | \ |
    I---o---O
    '''
    
    lattice_shape = [3,3]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[2,0], [0,2]])
    output_index = jnp.asarray([[2,2]])
    lattice_structure = N, input_index, output_index, lattice_shape

    tlnn = fm.Triangular_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn, 'tl33'

def get_tl44_E():
    '''
    Structure = 
    
    o---o---I---o
    | \ | \ | \ |
    o---o---o---o
    | \ | \ | \ |
    I---o---O---o
    | \ | \ | \ |
    o---o---o---o
    '''
    
    lattice_shape = [4,4]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[2,0], [0,2]])
    output_index = jnp.asarray([[2,2]])
    lattice_structure = N, input_index, output_index, lattice_shape

    tlnn = fm.Triangular_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn, 'tl44E'

def get_tl44():
    '''
    Structure = 
    
    o---o---o---I
    | \ | \ | \ |
    o---o---o---o
    | \ | \ | \ |
    o---o---o---o
    | \ | \ | \ |
    I---o---o---O
    '''
    
    lattice_shape = [4,4]
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[3,0], [0,3]])
    output_index = jnp.asarray([[3,3]])
    lattice_structure = N, input_index, output_index, lattice_shape

    tlnn = fm.Triangular_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn, 'tl44'

# %%
# Define hyperparameters for training
N_epoch = 1000
beta = 0.1
learning_rate = 0.1
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)


# %%
def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

N_case = 500



