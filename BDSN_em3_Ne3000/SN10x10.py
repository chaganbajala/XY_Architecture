#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

import diffrax, optax

import time
import pickle


import os
import sys

# Get the parent directory
current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")

sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

print("GPUs:", jax.devices())


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[7]:


import networks
import hps
from hps import seed_list, N_global_list, suffix_list, N_epoch, save_dir
name = "10x10"

k = 0
for suffix in suffix_list:
    suffix_list[k] = name + "_" + suffix
    k = k+1

print(suffix_list)

# Define Data
input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)

# Generate networks with specific number of super nodes
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

N, input_index, output_index, lattice_shape = hps.data[name]

def generate_NN(N_global):
    lattice_structure = N, input_index, output_index, lattice_shape
    if N_global>0:
        tlnn = networks.square_lattice_with_global_nodes(lattice_structure, coup_func, bias_func, cost_func)
        tlnn.set_global_bodes(N_global)
    else:
        tlnn = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
    return tlnn

tnn_list = [generate_NN(N_global) for N_global in N_global_list]

params_0 = tnn_list[0].get_initial_params()
y0 = tnn_list[0].get_initial_state(input_data)


# Define hyperparameters for training
beta = 0.1
learning_rate = 0.001
runtime = 100
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init

grad_method = networks.EP_grad(grad_params, sample_args)
lattice_grad_method = grad.EP_grad(grad_params, sample_args)

gm_list = [lattice_grad_method]
for k in range(1, len(tnn_list)):
    gm_list.append(grad_method)


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def multiple_init_func(nn_list: list[fm.Network], seed):
    params0_L = [tnn_list[0].get_initial_params(seed)]
    for k in range(1, len(N_global_list)):
        params_0 = tnn_list[k].get_initial_params(seed)
        params0_L.append((params0_L[0], params_0[1]))
        
    return params0_L

v_pm0L = jax.vmap(multiple_init_func, (None,0))(tnn_list, seed_list)



# In[ ]:
def v_train_func2(nn:fm.Network, v_params_0, grad_method, suffix, trainer=networks.BigDataMGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir)
    return x

def map_v_train_func2(nn_list: list[fm.Network], v_params0_L, grad_method_list, suffix_list, trainer=networks.BigDataMGD):
    y = map(v_train_func2, nn_list, v_params0_L, grad_method_list, suffix_list)
    return list(y)

for k in range(len(suffix_list)):
    t0 = time.time()
    nfL, costL = v_train_func2(tnn_list[k], v_pm0L[k], gm_list[k], suffix_list[k])
    save_list(nfL, np.asarray(costL))
    t1 = time.time()
    print(t1-t0)

