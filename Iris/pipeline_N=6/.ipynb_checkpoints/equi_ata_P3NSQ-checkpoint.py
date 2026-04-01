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
import lattices
import BD_Train
import tangent_grad as tg
sys.path.remove(parent_directory)

sys.path.append("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")
from functools import partial


# In[2]:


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


# In[3]:


train_inds = np.random.choice(np.arange(1, 50), size=40, replace=False)
print(train_inds)
test_inds = np.delete(np.arange(0,50), train_inds)

train_input = jnp.concatenate(input_data.reshape(3,50,4)[:,train_inds,:], axis=0)
train_target = jnp.concatenate(target.reshape(3,50,3)[:,train_inds,:], axis=0)

test_input = jnp.concatenate(input_data.reshape(3,50,4)[:,test_inds,:], axis=0)
test_target = jnp.concatenate(target.reshape(3,50,3)[:,test_inds,:], axis=0)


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


# In[5]:


def param_size(params_tree):
    S = 0
    for term in params_tree:
        if isinstance(term, np.ndarray) or isinstance(term, jnp.ndarray):
            S = S + term.size
        else:
            S = S + param_size(term)
    return S

def dense_size(N, N_in):
    S1 = (N-1)*N/2 - N_in*(N_in-1)/2
    S2 = 2*(N-N_in)
    return S1 + S2


# In[6]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

def get_lattice(lattice_shape):
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[1,0],[2,0],[3,0],[4,0]], dtype=jnp.int32)
    output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

    # Set the temperature
    T = 1e-3
    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index, lattice_shape

    nn_module = lattices.P3N_Square_Lattice
    #nn_module = fm.Square_Lattice
    #nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn


# In[7]:


L_list = [2,3,4,5,6,8,10,15]
for L in L_list:
    nn = get_lattice([6,L])
    params = nn.get_initial_params()
    print(L, param_size(params))


# In[8]:


for k in range(5, 40):
    print(k, dense_size(k, 4))


# In[9]:


Nl = {"SQ": {2:9, 3:11, 4:13, 5:15, 6:16, 8:19, 10:21, 15:26},
      "3NSQ": {2:10, 3:13, 4:15, 5:17, 6:19, 8:22, 10:25, 15:31}, 
      "P3NSQ": {2:10, 3:13, 4:15, 5:17, 6:19, 8:22, 10:25, 15:30},
      "4NSQ":{2:11, 3:14, 4:16, 5:19, 6:21, 8:25, 10:28, 15:35}}


# In[10]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))


def get_nn(N):
    nn_module = fm.General_XY_Network
    input_index = jnp.asarray([0,1,2,3], dtype=jnp.int32)
    output_index = jnp.asarray([N-3, N-2, N-1], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index
    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn


# In[11]:


N_epoch = 10000
beta = 0.1
learning_rate = 0.001
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 30
M_init = 5

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[2], batch_size, M_init

grad_method = grad.EP_grad(grad_params, sample_args)
tg_grad_method = tg.Tangent_EP_grad(grad_params, sample_args)


# In[12]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_N=6/"
def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=BD_Train.BigDataGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir, N_save=1000)
    return x


# In[13]:


task_name = "P3NSQ"


# In[16]:


N_case = 10
seeds = jnp.arange(0, N_case)*10213910


# In[17]:


for L in L_list:
    nn = get_nn(Nl[task_name][L])
    suffix = "L={0}_P3NSQ".format(L)
    v_params_0 = jax.vmap(init_func, (None,0))(nn, seeds)
    costL = v_train_func(nn, v_params_0, grad_method, suffix)

    save_list("costL_equi_node_{0}".format(suffix), np.asarray(costL))


# In[ ]:




