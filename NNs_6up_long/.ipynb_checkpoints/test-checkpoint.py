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

print(jax.__version__)
print(jax.devices())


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


import networks

grad_name = "log"
lattice_names = ["SQ", "TR", "NNSQ"]
shape_list = [[6,6], [8,8], [10,10], [15,15]]
NNs = {}
NNs.update({"SQ": fm.Square_Lattice})
NNs.update({"TR": fm.Triangular_Lattice})
NNs.update({"NNSQ": networks.NN_Square_Lattice})

if grad_name=="tlog":
    NNs = {}
    NNs.update({"SQ": networks.Tangent_Square_Lattice})
    NNs.update({"TR": networks.Tangent_Triangular_Lattice})
    NNs.update({"NNSQ": networks.Tangent_NN_SQL})


# In[4]:


# Define Data
input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)


# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

input_index = jnp.asarray([[1,1],[2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)


# In[6]:


def get_nn(lattice_shape, ln):
    N = lattice_shape[0] * lattice_shape[1]
    size_name = "{0}x{1}".format(*lattice_shape)
    lattice_structure = N, input_index, output_index, lattice_shape
    return NNs[ln](lattice_structure, coup_func, bias_func, cost_func), size_name


# In[7]:


N_epoch = 20000
beta = 0.1
learning_rate = 0.01
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)
if grad_name=="tlog":
    grad_method = networks.Tangent_EP_grad(grad_params, sample_args)


# In[8]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=networks.BigDataMGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir)
    return x

# In[9]:


for lattice_shape in shape_list:
    for name in lattice_names:
        nn, size_name = get_nn(lattice_shape, name)
        seeds = np.random.randint(0, 1000000, 100)
        print("seeds=", seeds)
        v_params_0 = jax.vmap(init_func, (None, 0))(nn, seeds)
        costL = v_train_func(nn, v_params_0, grad_method, suffix=size_name+name)
        save_list("longcostL_"+grad_name+'_'+size_name+'_'+name, costL)





