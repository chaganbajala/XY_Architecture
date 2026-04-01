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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

from functools import partial


# # Comparison during the Process of Training
# Here we compare how the node correlation and weight change during the training and assess the effect of lattice architecture

# In[2]:


import lattices
import BD_Train
import tangent_grad as tg

input_data = jnp.pi * (jnp.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = jnp.pi * (jnp.asarray([[0], [1], [1], [0]]) - 0.5)


# In[3]:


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

load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_NNSQs_compact_central/"
def load_params(ind, suffix):
    if ind<1001:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_0-999")
        params = paramsL[ind]
    else:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_{0}-{1}".format((ind//1000)*1000, (ind//1000)*1000+999))
        params = paramsL[ind%1000-1]
    del paramsL
    return params

def extract_vtree(ind, vtree):
    output = []
    for term in vtree:
        if isinstance(term, jnp.ndarray) or isinstance(term, np.ndarray):
            output.append(term[ind,...])
        else:
            output.append(extract_vtree(ind, term))
    return tuple(output)


# In[129]:

# In[4]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [15,15]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[6,6], [7,10]], dtype=jnp.int32)
output_index = jnp.asarray([[10,8]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

#sq = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
nn_sq = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_3nsq = lattices.NNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_p3nsq = lattices.P3N_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_4nsq = lattices.NNNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)


# In[5]:


nnL = {"SQ": nn_sq, "3NSQ": nn_3nsq,
           "P3NSQ": nn_p3nsq, "4NSQ": nn_4nsq}


# In[6]:


paramsL = {"SQ": load_data("paramsL_SQ_no89"),
           "3NSQ": load_data("paramsL_3NSQ_no68"),
           "P3NSQ": load_data("paramsL_P3NSQ_no15"),
           "4NSQ": load_data("paramsL_4NSQ_no23")
                             }


# In[152]:


def compute_image(name, params_ind, sample_order):
    params = paramsL[name][params_ind]
    seeds = jnp.arange(0, 10) * 312441890
    y0 = jax.vmap(nnL[name].get_initial_state, in_axes=(None, 0))(input_data, seeds)
    mys = jax.vmap(nnL[name].thermalize_network, in_axes=(0, None, None, None))(
        y0, target, 0.0, params
    )
    # return the array you imshow
    dSx, dSy = jnp.cos(mys[:,1,...])-jnp.cos(mys[:,0,...]), jnp.sin(mys[:,1,...]) - jnp.sin(mys[:,0,...])
    return jnp.square(dSx.mean(axis=0)) + jnp.square(dSy.mean(axis=0))


# In[168]:


def v_compute_image(name, params_ind, sample_order):
    suffix = name
    v_params = load_params(params_ind, suffix)
    seeds = jnp.arange(0, 10) * 312441890
    y0 = jax.vmap(nnL[name].get_initial_state, in_axes=(None, 0))(input_data, seeds)
    #print(y0.shape)
    mys = jax.vmap(
        jax.vmap(nnL[name].thermalize_network, (0, None, None, None)), in_axes=(None, None, None, 0))(
        y0, target, 0.0, v_params
    )
    # return the array you imshow
    #print(mys.shape)
    dSx, dSy = jnp.cos(mys[:,:,1,...])-jnp.cos(mys[:,:,0,...]), jnp.sin(mys[:,:,1,...]) - jnp.sin(mys[:,:,0,...])
    return jnp.square(dSx.mean(axis=1)) + jnp.square(dSy.mean(axis=1))


# In[ ]:


dSL_sq = []
dSL_3nsq = []
dSL_p3nsq = []
dSL_4nsq = []

for k in range(0, 20001, 100):
    if k==20000:
        k = k-1
    t0 = time.time()
    dSL_sq.append(v_compute_image("SQ", k, 0))
    dSL_3nsq.append(v_compute_image("3NSQ", k, 0))
    dSL_p3nsq.append(v_compute_image("P3NSQ", k, 0))
    dSL_4nsq.append(v_compute_image("4NSQ", k, 0))
    t1 = time.time()
    print(k, t1-t0)
    
save_list("dSL_sq", dSL_sq)
save_list("dSL_3nsq", dSL_3nsq)
save_list("dSL_p3nsq", dSL_p3nsq)
save_list("dSL_4nsq", dSL_4nsq)


# In[94]:
'''
param_ind_range = np.arange(0, 20001, 100)

fig, ax = plt.subplots(1,2,figsize=(6,3))
ax[0].plot(param_ind_range, np.asarray(dSL_sq)[:,10,8])
ax[0].plot(param_ind_range, np.asarray(dSL_3nsq)[:,10,8])
ax[0].plot(param_ind_range, np.asarray(dSL_p3nsq)[:,10,8])
ax[0].plot(param_ind_range, np.asarray(dSL_4nsq)[:,10,8])

ax[1].plot(param_ind_range, np.asarray(dSL_sq).sum(axis=(1,2)), label="SQ")
ax[1].plot(param_ind_range, np.asarray(dSL_3nsq).sum(axis=(1,2)), label="3NSQ")
ax[1].plot(param_ind_range, np.asarray(dSL_p3nsq).sum(axis=(1,2)), label="P3NSQ")
ax[1].plot(param_ind_range, np.asarray(dSL_4nsq).sum(axis=(1,2)), label="4NSQ")

ax[1].legend()
fig.tight_layout()
fig.savefig("ave_IO_response.pdf", dpi=150)
fig.savefig("ave_IO_response.png", dpi=150)
'''




