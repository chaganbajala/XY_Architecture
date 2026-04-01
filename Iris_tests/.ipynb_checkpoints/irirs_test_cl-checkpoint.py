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

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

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


# In[3]:


import sklearn
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
Y = iris.target

def rescale_data(X, vmin=-jnp.pi/2, vmax=jnp.pi/2):
    X_scale = jnp.max(X) - jnp.min(X)
    return vmin + (X-jnp.min(X))/X_scale * (vmax-vmin)

input_data = jnp.transpose(jax.vmap(rescale_data, 1)(X))

N_Y = Y.shape[0]
target = jnp.zeros([N_Y, 3])

flip_inds = jnp.asarray([jnp.arange(0,N_Y), Y]).transpose()
target = target.at[flip_inds[:,0], flip_inds[:,1]].set(1.)
target = (target-0.5)*jnp.pi


# In[4]:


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


# In[15]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [9,4]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [3,0], [5,0], [7,0]], dtype=jnp.int32)
output_index = jnp.asarray([[2,lattice_shape[1]-1],[4,lattice_shape[1]-1],[6,lattice_shape[1]-1]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

nn_module = lattices.NNNN_Square_Lattice
#nn_module = fm.Square_Lattice
#nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

tnn = tg.Tangent_NN(nn)




#tnn = Classification_NN(tnn)
params_0 = init_func(tnn, 12923431)
y0 = nn.get_initial_state(input_data, seed=10)


# In[18]:


N_epoch = 20000
beta = 0.1
learning_rate = 0.0001

runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 50
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[2], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)
tg_grad_method = tg.Tangent_EP_grad(grad_params, sample_args)


# In[19]:


def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def optax_train_func(nn:fm.Network, params_0, grad_method):
    train_task = train.optax_optimize(grad_method, nn, params_0, optimizer=optax.adamax)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL


# In[20]:


costL, paramsL = train_func(tnn, params_0, tg_grad_method)


# In[21]:


plt.plot(costL)


# In[26]:


save_list("paramsL_4nsq_IOside_9x4", paramsL)
save_list("costL_4nsq_IOside_9x4", costL)





