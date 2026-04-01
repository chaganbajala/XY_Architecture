#!/usr/bin/env python
# coding: utf-8

# In[8]:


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

print(jax.__version__)
print(jax.devices())


# In[9]:squeu

print("start")
current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")

sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)


start_k = 0


input_data = jnp.asarray([[-1, -1],[-1,1], [1,-1], [1,1]]) * jnp.pi/2
target = jnp.asarray([[-1],[1], [1], [-1]])* jnp.pi/2


# In[11]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [5,5]


# In[31]:


N = 3
node_inds = []
for k in range(1,N+1):
    for l in range(1, N+1):
        node_inds.append([k,l])
        
io_choices = []

N_nodes = len(node_inds)
for k in range(N_nodes):
    for l in range(k+1, N_nodes):
        for m in range(N_nodes):
            if (m!=l) and (m!=k):
                io_choices.append([node_inds[k], node_inds[l], node_inds[m]])
                
def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

save_list("io_choices", io_choices)
save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_5x5_lattice/"

# In[53]:


# Define hyperparameters for training
N_epoch = 12000
beta = 0.1
learning_rate = 0.001
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)


# In[54]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def get_nn(lattice_shape, input_index, output_index):
    N = lattice_shape[0] * lattice_shape[1]
    lattice_structure = N, input_index, output_index, lattice_shape
    nn = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return nn


# In[55]:



for k in range(start_k + 0, start_k + 42):
    io_choice = io_choices[k]
    input_index = jnp.asarray(io_choice[0:2])
    output_index = jnp.asarray([io_choice[2]])
    suffix = "_in={0}_out={1}".format(input_index, output_index)
    nn = get_nn(lattice_shape, input_index, output_index)
    seed_list = np.random.randint(0, 10000, 100)
    print(suffix, ":", seed_list)
    v_params_0 = jax.vmap(init_func, (None, 0))(nn, seed_list)
    costL, paramsL = jax.vmap(train_func,(None,0,None))(nn, v_params_0, grad_method)
    save_list(save_dir+"costL"+suffix, costL)
    save_list(save_dir+"paramsL"+suffix, paramsL)


# In[ ]:




