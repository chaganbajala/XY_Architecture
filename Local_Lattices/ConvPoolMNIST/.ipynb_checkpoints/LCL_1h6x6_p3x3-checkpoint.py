#!/usr/bin/env python
# coding: utf-8

# In[1]:


import jax
import diffrax
import optax
import jax.numpy as jnp

import numpy as np
import matplotlib.pyplot as plt

import time
import gc
import pickle

print(gc.collect())

# In[2]:


import sys
sys.path.append('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')
import EPFlax
import mnist_module
from mnist_module import mnist_task as mtk
from EPFlax import model as lm
from EPFlax import grad
from EPFlax import train
sys.path.remove('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')


# In[3]:


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

directory = "/zeropoint/u/qinwang/notebooks/EP/MNIST_data/"

sorted_train_data = load_data(directory + "sorted_train_data")
sorted_train_target = load_data(directory + "sorted_train_target")
sorted_test_data = load_data(directory + "sorted_test_data")
sorted_test_target = load_data(directory + "sorted_test_target")

train_data = np.concatenate(sorted_train_data)
train_target = np.concatenate(sorted_train_target)
test_data = np.concatenate(sorted_test_data)
test_target = np.concatenate(sorted_test_target)


# In[2]:


import networks


# In[3]:


def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

tol = 1e-5
maxtime = 10000
opt_params = (tol, maxtime)

optimizer = optax.adam(learning_rate=0.1)
nn = networks.LCL_1h6x6_p3x3(cost_func, optimizer=optimizer, opt_params=opt_params)
nn = networks.LCL_1h6x6_p3x3(cost_func, optimizer=optimizer)
#nn = networks.LCL_1h3x3(cost_func)


# In[4]:


sample_data = jnp.zeros([1,28,28])
input_data = jnp.zeros([5,1,28,28])
target = jnp.zeros([5,10])
rng = jax.random.key(100)
params_0 = nn.get_initial_params(rng, sample_data)
y0 = nn.get_initial_state(input_data)


# In[5]:


N_epoch = 300
beta = 0.1
learning_rate = 1e-4
runtime = 100
rtol = 1e-3
atol = 1e-6

batch_size = 200
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init


# In[6]:


nn.show_hyperparams()


# In[7]:


grad_method = grad.EP_grad(grad_params, sample_args)
train_task = train.Layerwise_mgd(grad_method, nn, params_0)
epoch_proj = mtk.Mnist_epoch_task(grad_method, nn, params_0)
task_name = nn.__class__.__name__


suffix = '_{0}_BS={1}_M={2}_eta={3}'.format(task_name, batch_size, M_init, learning_rate)
costL, paramsL = epoch_proj.train(N_epoch, learning_rate, batch_size, train_data, train_target, r=0.8, show_process=True, dynamical_save = True, suffix=suffix)


# In[ ]:




