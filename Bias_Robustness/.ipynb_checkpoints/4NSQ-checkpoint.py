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

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

from functools import partial


# In[2]:


import lattices
import BD_Train
import tangent_grad as tg
from perturbation import Perturb_Input_Lattice

input_data = jnp.pi * (jnp.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = jnp.pi * (jnp.asarray([[0], [1], [1], [0]]) - 0.5)


# In[3]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[4]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [21,21]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[10,10], [11,11]], dtype=jnp.int32)
output_index = jnp.asarray([[12,12]], dtype=jnp.int32)

optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

nn_module = lattices.NNNN_Square_Lattice
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

'''
nn_3NSQ = lattices.NNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_p3NSQ = lattices.P3N_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_4NSQ = lattices.NNNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_SQ = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
'''

# In[25]:


N_case = 100
seeds = jnp.arange(0, N_case)
params_0 = jax.vmap(init_func, (None,0))(nn, seeds)
y0 = nn.get_initial_state(input_data, seed=10)


# In[48]:


def add_bias(params, variance, shape, seed = 100):
    coupling = params[0]
    v_W = jnp.mean(jnp.asarray(jax.tree_util.tree_map(jnp.var, coupling)))
    bias = lattices.gaussian_field(jnp.sqrt(v_W)*variance, shape, seed)
    return coupling, bias


# In[53]:


p_in = Perturb_Input_Lattice(nn, ind_fixed=jnp.asarray([[10,10]]), dy=0.00001, optimizer=optimizer)


# In[54]:


directory = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Bias_Robustness"
folder_name = nn.__class__.__name__
os.makedirs(directory + folder_name, exist_ok=True)

noise_seeds = seeds*100
bias_amp = jnp.arange(0, 200)*0.01
N_fold = 200
for variance in bias_amp:
    noise_seeds = jnp.asarray(np.random.randint(0, 1000000, N_case))
    print(noise_seeds)
    params = jax.vmap(add_bias, (0, None, None, 0))(params_0, variance, lattice_shape, noise_seeds)
    t0 = time.time()
    y_init, y_equi, y_per = jax.vmap(p_in, (None, 0, None))(N_fold, params, 100)
    t1 = time.time()
    save_list(directory + folder_name+"/ye_"+"amp={0:.2f}".format(variance), y_equi)
    save_list(directory + folder_name+"/yp_"+"amp={0:.2f}".format(variance), y_per)
    print(t1-t0)


# In[55]:


jnp.abs(y_per - y_equi).max()


# In[ ]:




