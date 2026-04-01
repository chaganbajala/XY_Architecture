#!/usr/bin/env python
# coding: utf-8

# In[1]:


import jax
import jax.numpy as jnp

import numpy as np
import diffrax
import optax

import time
import os
import sys
import pickle

import matplotlib.pyplot as plt

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import matplotlib.cm as cm


current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

from functools import partial


# In[2]:


import lattices
import BD_Train
import tangent_grad as tg

input_data = jnp.pi * (jnp.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = jnp.pi * (jnp.asarray([[0], [1], [1], [0]]) - 0.5)


# In[3]:


class NonZeroInit_Lattice:
    def __init__(self, original:fm.Square_Lattice):
        self.original = original
    
    '''
    def get_initial_state(self, input_data, seed=0):
        rng = jax.random.key(seed)
        N_data = input_data.shape[0]
        y0 = jax.random.uniform(rng, shape=(N_data, *self.network_structure[3]), minval=-jnp.pi, maxval=jnp.pi)
        return y0
    '''
    
    def get_initial_params(self, seed):
        W, bias = self.original.get_initial_params(seed)
        N = self.original.network_structure[0]
        W = jax.tree_util.tree_map(lambda x: jnp.add(x, 0.000*jnp.sqrt(1/N)), W)
        return W, bias
    
    def __getattr__(self, name):
        # Delegate any undefined methods to the original class
        return getattr(self.original, name)


class Reg_Network:
    def __init__(self, original:fm.Network):
        self.original = original
        
    def set_reg(self, reg=0.1):
        self.reg = reg
        
    def params_norm(self, params):
        return 0.
    
    def regularizer(self, params):
        return 0.
    
    def __getattr__(self, name):
        # Delegate any undefined methods to the original class
        return getattr(self.original, name)

class Bias_Reg_Lattice:
    
    def __init__(self, original:Reg_Network):
        self.original = original
    
    def params_norm(self, bias):
        
        h, psi = bias[0], bias[1]
        N_row, N_col = bias[0].shape
        
        h_hor = jnp.roll(h ,shift=[0,-1], axis=(0,1))[:, 0: N_col-1]
        h_ver = jnp.roll(h ,shift=[-1,0], axis=(0,1))[0: N_row-1, :]
        
        psi_hor = jnp.roll(psi ,shift=[0,-1], axis=(0,1))[:, 0: N_col-1]
        psi_ver = jnp.roll(psi ,shift=[-1,0], axis=(0,1))[0: N_row-1, :]
        
        E_hor = jnp.square(h[:, 0: N_col-1]) + jnp.square(h_hor) - 2 * h[:, 0: N_col-1] * h_hor * jnp.cos(psi[:, 0: N_col-1] - psi_hor)
        E_ver = jnp.square(h[0: N_row-1, :]) + jnp.square(h_ver) - 2 * h[0: N_row-1, :] * h_ver * jnp.cos(psi[0: N_row-1, :] - psi_ver)
        
        aE_hor = 1. - jnp.cos(psi[:, 0: N_col-1] - psi_hor)
        aE_ver = 1. - jnp.cos(psi[0: N_row-1, :] - psi_ver)
        
        return jnp.sum(E_hor) + jnp.sum(E_ver) + jnp.sum(aE_hor) + jnp.sum(aE_ver)
    
    def regularizer(self, params):
        return self.reg * self.params_norm(params[1])
    
    def __getattr__(self, name):
        # Delegate any undefined methods to the original class
        return getattr(self.original, name)

def extract_tuple_term(ty, ind):
    output = []
    for term in ty:
        if isinstance(term, jnp.ndarray) or isinstance(term, np.ndarray):
            output.append(term[ind,...])
        else:
            output.append(extract_tuple_term(term, ind))
    return tuple(output)
    
class EP_grad(grad.EP_grad):
    
    def get_params_gradient(self, y0, target, nn, network_params):
        # Get free equilibrium
        #run_func = jax.jit(lambda y0, target, beta: self.run_network(y0, target, nn, network_params, beta))
        #free_equi = run_func(y0, target, 0)
        #nudge_equi = run_func(free_equi, target, beta)
        t0 = time.time()
        N_data = target.shape[0]
        N_params = sum(jax.tree_util.tree_leaves(jax.tree.map(jnp.size, network_params)))
        
        #print(1, time.time()-t0)
        #t0 = time.time()
        
        mean_fun = lambda x: jnp.mean(x, axis=0)
        sum_func = lambda x: jnp.sum(x, axis=0)
        mean_divide_func = lambda x: jnp.divide(x, N_data)
        zero_func = lambda x: jnp.multiply(x, 0)
        
        #print(2, time.time()-t0)
        #t0 = time.time()
        free_equi = nn.thermalize_network(y0, target, 0., network_params)
        #print(3, time.time()-t0)
        #t0 = time.time()
        nudge_equi = nn.thermalize_network(free_equi, target, self.beta, network_params)
        #print(4, time.time()-t0)
        #t0 = time.time()
        dEdParams_free = nn.params_derivative(extract_tuple_term(free_equi, 0), network_params)
        dEdParams_nudge = nn.params_derivative(extract_tuple_term(nudge_equi, 0), network_params)
        #print(5, time.time()-t0)
        #t0 = time.time()
        for k in range(1, N_data):
            dEdParams_free = jax.tree_util.tree_map(jnp.add, dEdParams_free, nn.params_derivative(extract_tuple_term(free_equi, k), network_params))
            dEdParams_nudge = jax.tree_util.tree_map(jnp.add, dEdParams_nudge, nn.params_derivative(extract_tuple_term(nudge_equi, k), network_params))
            
        #print(6, time.time()-t0)
        #t0 = time.time()
        mean_func = lambda x: jnp.divide(x, N_data)
        mean_dEdParams_free = jax.tree_util.tree_map(mean_func, dEdParams_free)
        mean_dEdParams_nudge = jax.tree_util.tree_map(mean_func, dEdParams_nudge)
        #print(7, time.time()-t0)
        #t0 = time.time()
        gradient = jax.tree_util.tree_map(jnp.subtract, mean_dEdParams_nudge, mean_dEdParams_free)
        
        cost = jax.vmap(nn.distance_function, (0, 0, None))(free_equi, target, network_params)
        del free_equi, nudge_equi
        
        return jnp.mean(cost), jax.tree_util.tree_map(self.devided_by_beta, gradient)
 




def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def add_bias(params, variance, shape, seed = 100):
    coupling = params[0]
    bias = lattices.gaussian_field(variance, shape, seed)
    return coupling, bias

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[ ]:





# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [7,7]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,1], [2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

nn_module = lattices.NNNN_Square_Lattice
#nn_module = fm.Square_Lattice
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
#nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

reg_nn = Reg_Network(nn)

pnn = Bias_Reg_Lattice(reg_nn)
tnn = tg.Tangent_NN(nn)
#tnn.set_reg(0.0)


# In[6]:


params_0 = init_func(tnn, 1231)
#y0 = nn.get_initial_state(input_data, seed=10)


# In[7]:


N_epoch = 30000
beta = 0.1
learning_rate = 0.01

runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 10

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[2], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)
tg_grad_method = tg.Tangent_EP_grad(grad_params, sample_args)


# In[8]:


def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def optax_train_func(nn:fm.Network, params_0, grad_method):
    train_task = train.optax_optimize(grad_method, nn, params_0, optimizer=optax.adamax)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL


# In[9]:
print("Thermolization Method: OPT")

costL, paramsL = train_func(tnn, params_0, tg_grad_method)


# In[ ]:


save_list("paramsL_test30k_opt", paramsL)
save_list("costL_test30k_opt", costL)






