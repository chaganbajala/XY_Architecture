#!/usr/bin/env python
# coding: utf-8

# In[1]:


import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

import time
import pickle


# In[2]:


import sys
sys.path.append('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')


# In[3]:


print(jax.devices())


# # This test the training performance for graph with dnn embedded.

# In[4]:


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[5]:


# Define Data
input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)


# In[6]:



# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

def get_gnn5():
    N = 5
    input_index = jnp.asarray([0, 1])
    output_index = jnp.asarray([N-1])
    network_structure = N, input_index, output_index
    edges = jnp.asarray([[0,2],[0,3],[1,2],[1,3],[2,4],[3,4]])
    gnn = fm.Graph_Network(network_structure, coup_func, bias_func, cost_func, edges = edges)
    return gnn

def get_embeded_gnn9():
    N = 9
    input_index = jnp.asarray([0, 4])
    output_index = jnp.asarray([N-1])
    network_structure = N, input_index, output_index
    edges = jnp.asarray([[0,1],[0,3],[1,2],[2,5],[2,4],[3,4],[3,6],[5,8],[6,7],[7,8]])
    gnn = fm.Graph_Network(network_structure, coup_func, bias_func, cost_func, edges = edges)
    return gnn


# In[7]:


gnn5 = get_gnn5()
emgnn9 = get_embeded_gnn9()


# In[8]:


# Define hyperparameters for training
N_epoch = 1000
beta = 0.1
learning_rate = 0.1
runtime = 100
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 10

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[2], batch_size, M_init

grad_method = grad.Reg_EP_grad(grad_params, sample_args)


# In[9]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL


# In[10]:


N_case = 500
seeds = np.arange(0, N_case)
v_params_0_gnn5 = jax.vmap(init_func, (None,0))(gnn5, seeds)
v_params_0_emgnn9 = jax.vmap(init_func, (None,0))(emgnn9, seeds)
save_list('v_params_0_gnn5_M={0}'.format(M_init), v_params_0_gnn5)
save_list('v_params_0_emgnn9_M={0}'.format(M_init), v_params_0_emgnn9)


# In[11]:
print("M_init=", M_init)

costL0, paramsL0 = jax.vmap(train_func, (None,0,None))(gnn5, v_params_0_gnn5, grad_method)
costL1, paramsL1 = jax.vmap(train_func, (None,0,None))(emgnn9, v_params_0_emgnn9, grad_method)


# In[12]:


save_list('costL_gnn5_M={0}'.format(M_init), costL0)
save_list('paramsL_gnn5_M={0}'.format(M_init), paramsL0)
save_list('costL_emgnn9_M={0}'.format(M_init), costL1)
save_list('paramsL_emgnn9_M={0}'.format(M_init), paramsL1)


# In[ ]:





# In[ ]:




