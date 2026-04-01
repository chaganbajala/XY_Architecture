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


class Reg_AtA_SQL(rm.General_XY_Network):
    # This implements a lattice in which all nodes are connected to each other.
    # The weights are regularized so that unneeded connections could be ruled out.
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, 
                 network_type='general XY', structure_name='all to all', reg=0.):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, network_type, structure_name)
        
        self.lattice_shape = self.network_structure[-1]
        self.network_structure = self.network_structure[0:3]
        # network_structure = N, input_index, output_index
        self.set_reg(reg)
        self.DM = self.get_dist_matrix()
    
    def get_dist_matrix(self):
        nrow, ncol = self.lattice_shape
        N = self.network_structure[0]
        D0 = jnp.arange(0,N)[None,:]
        D0 = jnp.abs(D0 - D0.T)
        return D0//ncol + D0%ncol
        #return jnp.sqrt(jnp.square(D0//ncol) + jnp.square(D0%ncol))
        
    def params_norm(self, params):
        W = params[0]
        return jnp.abs(jnp.sum(jnp.abs(W)*self.DM)-self.network_structure[0])
    
    def regularizer(self, params):
        return self.reg * self.params_norm(params)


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


paramsLs = {"4NSQ": load_data("paramsL_4NSQ_no23"), 
           "P3NSQ": load_data("paramsL_P3NSQ_no15"), 
           "3NSQ": load_data("paramsL_3NSQ_no68"), 
           "SQ": load_data("paramsL_SQ_no89")
          }

equi_param_num = {"SQ": 41, 
                 "3NSQ": 49,
                 "P3NSQ": 49, 
                 "4NSQ": 57}


# In[6]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

def get_flat_ind(x, lattice_shape):
    ncol = lattice_shape[1]
    return x[:,0]*ncol + x[:,1]

def get_nn():
    nn_module = fm.General_XY_Network
    N = 15*15
    input_index = jnp.asarray([0,1], dtype=jnp.int32)
    output_index = jnp.asarray([N-1], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index
    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn


def get_reg_nn():
    lattice_shape = [15,15]
    input_index = get_flat_ind(jnp.asarray([[6,6],[7,10]]), lattice_shape)
    output_index = get_flat_ind(jnp.asarray([[10,8]]), lattice_shape)

    N = lattice_shape[0] * lattice_shape[1]
    network_structure = N, input_index, output_index, lattice_shape
    reg = 0.01
    optimizer = optax.adam(0.01)
    opt_params=(1e-5, 10000)
    nn = Reg_AtA_SQL(network_structure, coup_func, bias_func, cost_func, reg=reg) #, optimizer=optimizer, opt_params=opt_params)
    return nn


# In[7]:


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


# In[8]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_NNSQs_compact_central/equi_node/"
def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=BD_Train.BigDataGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir, N_save=1000)
    return x


# In[9]:


N_case = 10
seeds = jnp.arange(0, N_case)*10213910

nn = get_nn()
reg_nn = get_reg_nn()



# In[11]:


suffix = "225nodes_reg"
v_params_0 = jax.vmap(init_func, (None,0))(nn, seeds)
costL = v_train_func(nn, v_params_0, grad_method, suffix)

save_list("costL_equi_node_{0}".format(suffix), np.asarray(costL))


# In[ ]:




