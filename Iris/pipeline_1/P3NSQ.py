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


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [5,2]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

nn_module = lattices.P3N_Square_Lattice
#nn_module = fm.Square_Lattice
#nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

tnn = tg.Tangent_NN(nn)
#tnn.set_reg(0.0)


# In[6]:


class Classification_NN:
    def __init__(self, original:fm.Square_Lattice):
        self.original = original
        
    def inferece_func(self, y, target):
        Y = jnp.argmax(jnp.sin(target))
        output_index = self.network_structure[2]
        y_out = y[output_index[:,0], output_index[:,1]]
        res = jnp.argmax(jnp.sin(y_out))
        return jnp.sum(res==Y)
    
    def distance_function(self, y, target, network_params):
        return self.inferece_func(y, target)

    def __getattr__(self, name):
        # Delegate any undefined methods to the original class
        return getattr(self.original, name)


# In[7]:


#tnn = Classification_NN(tnn)
N_case = 100
v_params_0 = jax.vmap(init_func, (None,0))(tnn, jnp.arange(0,N_case)*1231)


# In[8]:


N_epoch = 5000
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


# In[9]:


def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, train_input, train_target, show_process=True)
    return costL, paramsL

def optax_train_func(nn:fm.Network, params_0, grad_method):
    train_task = train.optax_optimize(grad_method, nn, params_0, optimizer=optax.adamax)
    costL, paramsL = train_task.train(N_epoch, learning_rate, train_input, train_target, show_process=True)
    return costL, paramsL


# In[10]:


save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_1"
def v_train_func(nn:fm.Network, v_params_0, grad_method, suffix, trainer=BD_Train.BigDataGD):
    train_task = trainer(grad_method, nn, v_params_0)
    x = train_task.vtrain(N_epoch, learning_rate, input_data, target, show_process=True, suffix=suffix, directory=save_dir, N_save=1000)
    return x


# In[11]:


task_name = "L={0}_P3NSQ".format(lattice_shape[1])
costL = v_train_func(tnn, v_params_0, grad_method, suffix=task_name)


# In[14]:


save_list("costL_".format(lattice_shape[1])+task_name, np.asarray(costL))



lattice_shape = [5,3]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

tnn = tg.Tangent_NN(nn)

v_params_0 = jax.vmap(init_func, (None,0))(tnn, jnp.arange(0,N_case)*1231)
task_name = "L={0}_P3NSQ".format(lattice_shape[1])
costL = v_train_func(tnn, v_params_0, grad_method, suffix=task_name)
save_list("costL_".format(lattice_shape[1])+task_name, np.asarray(costL))



lattice_shape = [5,4]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

tnn = tg.Tangent_NN(nn)

v_params_0 = jax.vmap(init_func, (None,0))(tnn, jnp.arange(0,N_case)*1231)
task_name = "L={0}_P3NSQ".format(lattice_shape[1])
costL = v_train_func(tnn, v_params_0, grad_method, suffix=task_name)
save_list("costL_".format(lattice_shape[1])+task_name, np.asarray(costL))


lattice_shape = [5,5]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)

tnn = tg.Tangent_NN(nn)

v_params_0 = jax.vmap(init_func, (None,0))(tnn, jnp.arange(0,N_case)*1231)
task_name = "L={0}_P3NSQ".format(lattice_shape[1])
costL = v_train_func(tnn, v_params_0, grad_method, suffix=task_name)
save_list("costL_".format(lattice_shape[1])+task_name, np.asarray(costL))