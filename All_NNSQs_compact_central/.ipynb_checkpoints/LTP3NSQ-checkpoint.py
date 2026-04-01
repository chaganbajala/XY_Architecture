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

import matplotlib.pyplot as plt

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

input_data = jnp.pi * (jnp.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = jnp.pi * (jnp.asarray([[0], [1], [1], [0]]) - 0.5)


# In[3]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [15,15]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[6,6],[7,10]], dtype=jnp.int32)
output_index = jnp.asarray([[10,8]], dtype=jnp.int32)

# Set the temperature
T = 1e-3

lattice_structure = N, input_index, output_index, lattice_shape

task_name = "P3NSQ"
nn_module = lattices.P3N_Square_Lattice
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)


tnn = tg.Tangent_NN(nn)


N_epoch = 20000
beta = 0.1
learning_rate = 0.01
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 5

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[2], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)
tg_grad_method = tg.Tangent_EP_grad(grad_params, sample_args)


# In[6]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def optax_train_func(nn:fm.Network, params_0, grad_method):
    train_task = train.optax_optimize(grad_method, nn, params_0, optimizer=optax.adamax)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_NNSQs_compact_central/"
def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=BD_Train.BigDataGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir)
    return x


# In[7]:


N_case = 100
seeds = jnp.arange(0,N_case)*10220
v_params_0 = jax.vmap(init_func, (None, 0))(tnn, seeds)


# In[8]:


costL = v_train_func(tnn, v_params_0, tg_grad_method, suffix=task_name)


# In[ ]:

import pickle

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)
        
save_list("costL_"+task_name, np.asarray(costL))


