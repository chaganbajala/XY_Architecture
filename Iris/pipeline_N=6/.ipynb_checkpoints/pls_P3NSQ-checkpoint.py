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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

def load_params(ind, suffix, load_dir):
    if ind<1001:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_0-999")
        params = paramsL[ind]
    else:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_{0}-{1}".format((ind//1000)*1000, (ind//1000)*1000+999))
        params = paramsL[ind%1000-1]
    del paramsL
    return params

def extract_vtree(ind, vtree):
    output = []
    for term in vtree:
        if isinstance(term, jnp.ndarray) or isinstance(term, np.ndarray):
            output.append(term[ind,...])
        else:
            output.append(extract_vtree(ind, term))
    return tuple(output)


# In[2]:


import sklearn
from sklearn.datasets import load_iris

#trial_class = 0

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


import re

# Remove brackets and split by one or more spaces
# 1. Strip the brackets

def get_numbers(list_string):
    cleaned_string = list_string.strip('[]')
    # 2. Use regex to split by any number of spaces
    number_strings = re.split(r'\s+', cleaned_string.strip())

    # Convert each string item to a number
    number_list = [float(item) for item in number_strings if item]

    # Convert to integers if all are whole numbers
    if all(num.is_integer() for num in number_list):
        number_list = [int(num) for num in number_list]
    return np.asarray(number_list)


# In[ ]:





# In[4]:


all_train_inds = {"SQ": get_numbers("[29 16  5  1 42 36  9  2 47 17 35 15 43 33 10 22 39 34 37 21 46 48 28 27 30 45 38 18 14  4 12 20 25 23  7 32 11  6 26  3]"),
              "3NSQ": get_numbers("[39 48 41 19 30 23  4 42  2  1 46 26 25 27 20 45 44 28 13 12 16  6  3 32 11 36 33 47 15  7  9 17 43 29 24 49 18 21 35 40]"), 
              "P3NSQ": get_numbers("[ 4 48  2 40 18 24 44 22 30  7 42 11 38 37 32  9 12 33 19 26  1 47 23 49 35 34  8 15 10 25 13 16 31  6 39 41  3 20 29 21]"), 
              "4NSQ": get_numbers("[36  9 40 26 22 39 20 16 24 45 35  5 42 12 41 46 49 25 33 13  7 27 30 44 32 38 43 10 37 47  4 29  6 14  2 48 11  1 34  8]")}

nn_modules = {"SQ": fm.Square_Lattice, 
             "3NSQ": lattices.NNN_Square_Lattice, 
             "P3NSQ": lattices.P3N_Square_Lattice, 
             "4NSQ": lattices.NNNN_Square_Lattice}


# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

def generate_network(lattice_shape, nn_module):
    N = lattice_shape[0] * lattice_shape[1]
    input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
    output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index, lattice_shape

    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn, lattice_shape, input_index, output_index

def inference_func(y, Y, input_index, output_index):
    return jnp.mean(jnp.sin(y[:, output_index[:,0], output_index[:,1]]).argmax(axis=1) == Y)


# In[6]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_N=6/pipeline_L=6/"
L_list = [2,3,4,5,6,8,10,15]

def get_pls(task_name):
    pl_train_dict = {}
    pl_test_dict = {}
    for L in L_list:
        nn, lattice_shape, input_index, output_index = generate_network([6,L], nn_modules[task_name])

        train_inds = all_train_inds[task_name]
        test_inds = np.delete(np.arange(0,50), train_inds)

        train_input = jnp.concatenate(input_data.reshape(3,50,4)[:,train_inds,:], axis=0)
        train_target = jnp.concatenate(target.reshape(3,50,3)[:,train_inds,:], axis=0)
        Y_train = jnp.concatenate(Y.reshape(3,50)[:,train_inds], axis=0)

        test_input = jnp.concatenate(input_data.reshape(3,50,4)[:,test_inds,:], axis=0)
        test_target = jnp.concatenate(target.reshape(3,50,3)[:,test_inds,:], axis=0)
        Y_test = jnp.concatenate(Y.reshape(3,50)[:,test_inds], axis=0)

        pl_train = []
        pl_test = []
        print(task_name, "L={0}:".format(L))
        for k in np.arange(0, 10000, 100):
            if k ==10000:
                k=k-1
            t0 = time.time()
            y0 = nn.get_initial_state(test_input)
            v_params = load_params(k, "L={0}_{1}".format(L, task_name), load_dir)
            y = jax.vmap(nn.thermalize_network, (None, None, None, 0))(y0, test_target, 0., v_params)
            pl_test.append(jax.vmap(inference_func, (0,None,None,None))(y, Y_test, input_index, output_index))
            
            y0 = nn.get_initial_state(train_input)
            v_params = load_params(k, "L={0}_{1}".format(L, task_name), load_dir)
            y = jax.vmap(nn.thermalize_network, (None, None, None, 0))(y0, train_target, 0., v_params)
            pl_train.append(jax.vmap(inference_func, (0,None,None,None))(y, Y_train, input_index, output_index))
            
            t1 = time.time()
            print(k, t1-t0, pl_train[-1][0], pl_test[-1][0])
            
        pl_train_dict.update({"L={0}".format(L): np.asarray(pl_train)})
        pl_test_dict.update({"L={0}".format(L): np.asarray(pl_test)})

    save_list("ppl_pl_train_{0}".format(task_name), pl_train_dict)
    save_list("ppl_pl_test_{0}".format(task_name), pl_test_dict)



# In[7]:


get_pls("P3NSQ")


# In[ ]:




