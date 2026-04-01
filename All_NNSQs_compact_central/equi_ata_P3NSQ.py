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


# In[4]:


paramsLs = {"4NSQ": load_data("paramsL_4NSQ_no23"), 
           "P3NSQ": load_data("paramsL_P3NSQ_no15"), 
           "3NSQ": load_data("paramsL_3NSQ_no68"), 
           "SQ": load_data("paramsL_SQ_no89")
          }

equi_param_num = {"SQ": 41, 
                 "3NSQ": 49,
                 "P3NSQ": 49, 
                 "4NSQ": 57}


# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))


def get_nn(task_name):
    nn_module = fm.General_XY_Network

    N = equi_param_num[task_name]
    input_index = jnp.asarray([0,1], dtype=jnp.int32)
    output_index = jnp.asarray([N-1], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index
    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn


# In[6]:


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


# In[7]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_NNSQs_compact_central/equi_ata/"
def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=BD_Train.BigDataGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir, N_save=1000)
    return x


# In[8]:


N_case = 100
seeds = jnp.arange(0, N_case)*10213910
task_name = "P3NSQ"
nn = get_nn(task_name)
v_params_0 = jax.vmap(init_func, (None,0))(nn, seeds)


# In[26]:


suffix = task_name
costL = v_train_func(nn, v_params_0, grad_method, suffix)

save_list("costL_equi_ata_{0}".format(task_name), np.asarray(costL))
# In[ ]:




