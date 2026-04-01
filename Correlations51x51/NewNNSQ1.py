#!/usr/bin/env python
# coding: utf-8

# In[1]:


import jax
import jax.numpy as jnp

import diffrax
import optax

import numpy as np
import matplotlib.pyplot as plt

import time
import pickle
import os
import sys


# In[2]:


current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)


# In[3]:


import funcs


# In[6]:


def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [51,51]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,1],[2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)

# Set the temperature
T = 1e-3

optimizer = optax.adamax(0.001)
opt_params = opt_params=(1e-6, 500000)

lattice_structure = N, input_index, output_index, lattice_shape

nn_name = "NNSQ1"
size = "{0}x{1}".format(*lattice_shape)

nn = funcs.Tangent_NN_SQL(lattice_structure, coup_func, bias_func, cost_func)
#nn = funcs.Tangent_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
params_0 = nn.get_initial_params(100)

p_out = funcs.Perturb_Output_Lattice(nn, ind_fixed=jnp.asarray([[25,25]]), dy=0.000001, optimizer=optimizer, opt_params=opt_params)


# In[28]:


N_case = 250
seeds = np.random.randint(0, 10000000, N_case)
print("seeds for params are:", seeds)
nn_paramsL = [funcs.init_func(nn, seed) for seed in seeds]
#nn_paramsL = jax.vmap(funcs.init_func, (None,0))(nn, seeds)

p_seeds = np.random.randint(0, 10000000, N_case)
N_fold = 1000
print("seeds for initial states are:", p_seeds)

y0L = []
y1L = []
y2L = []

for k in range(N_case):
    t0 = time.time()
    y0, y1, y2 = p_out(N_fold, nn_paramsL[k], p_seeds[k])
    y1L.append(y1)
    y2L.append(y2)
    t1 = time.time()
    print(k, t1-t0)
    
cy1_out = np.concatenate(y1L)
cy2_out = np.concatenate(y2L)
print("max deviation is:", np.max(np.abs(np.sin(cy1_out-cy2_out))))


# In[27]:


save_list("cy1_out_"+nn_name+size, cy1_out)
save_list("cy2_out_"+nn_name+size, cy2_out)

save_list("paramsL_"+nn_name+size, nn_paramsL)


# In[ ]:




