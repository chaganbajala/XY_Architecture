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


import networks
import hps

from networks import get_ladder, generate_inputs, network_module
from hps import init_func, train_func, N_case


# # This test the training performance of triangular lattices with different sizes.

# In[5]:

N_row = 1
N_input = 1


# In[15]:


N_list = [2,4,6,8,10,12]
nn_list = [get_ladder(N_row, N_col, N_input, network_module=network_module) for N_col in N_list]


# In[7]:

seeds = 100 * jnp.arange(0, N_case)
# In[17]:


from hps import grad_params, sample_args
grad_method = grad.Reg_EP_grad(grad_params, sample_args)

local_train_func = lambda lnn, params_0: train_func(lnn, params_0, grad_method, trainer=train.gradient_descent, input_data=input_data, target=target)


# In[21]:
hps.show_hps()

for obj in nn_list:
    lnn, name = obj
    #lnn.set_reg(0.1)
    input_data = generate_inputs(lnn, 100)
    target = input_data
    v_params_0 = jax.vmap(init_func, (None,0))(lnn, seeds)
    print(lnn.network_structure)
    costL, paramsL = jax.vmap(local_train_func,(None, 0))(lnn, v_params_0)
    networks.save_list('costL' + name, costL)


# In[12]:


networks.save_list('costL' + name, costL)


# In[ ]:




