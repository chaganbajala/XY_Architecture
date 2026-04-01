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


# In[2]:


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


# In[6]:


all_train_inds = {"SQ": get_numbers("[15 49 17 33 21 13 23 32 27 39 37 14 16 22 40  8 45 41 38  3  4  7 19 36 46 26 28 18 31 29 47  1  5  9 43 10 42 30 11 24]"),
              "3NSQ": get_numbers("[33 37 15 11 31 36 47 35  9  7 30 16 23  2 49 10 32 44 39 29 46 17  4 25 28 19  1 38 41 42  6 21 48 34 24 18  3 13  8 22]"), 
              "P3NSQ": get_numbers("[45 39  4 15 18  9 46  5 28 10 22  7 27 14 38 36 24 17  1 21 26 40 11 23 20 41 31  8  6 30 25 33 37 35  2 42 19 49  3 34]"), 
              "4NSQ": get_numbers("[24 18 22  9 30 13 26  3 37 43 38  4  7 47 12 44 40 15 49 39 19 46 11 31 21 14  2 23 41  1 42 25 16 27 34 10 20 28 32 17]"),
                 "el": get_numbers("[17  7 33 12 45  5 11 32 25 27 34 29 42  4 39 47 19 36 22  9 16  6 18 21 1 28 24 40 46 37 10 30 26 14  3  2  8 20 49 13]")}

nn_modules = {"SQ": fm.General_XY_Network, 
             "3NSQ": fm.General_XY_Network, 
             "P3NSQ": fm.General_XY_Network, 
             "4NSQ": fm.General_XY_Network,}


Nl = {"SQ": {2:9, 3:11, 4:13, 5:15, 6:16, 8:19, 10:21, 15:26},
      "3NSQ": {2:10, 3:13, 4:15, 5:17, 6:19, 8:22, 10:25, 15:31}, 
      "P3NSQ": {2:10, 3:13, 4:15, 5:17, 6:19, 8:22, 10:25, 15:30},
      "4NSQ":{2:11, 3:14, 4:16, 5:19, 6:21, 8:25, 10:28, 15:35}}

# In[7]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))


width = 6

def get_nn(layer_sizes):
    nn_module = fm.Layered_General_XY_Network
    input_index = jnp.asarray([1,3,5,7], dtype=jnp.int32)
    N_layer = len(layer_sizes) - 1
    output_index = jnp.asarray([N_layer*width+2, N_layer*width+4, N_layer*width+6], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)
    N = sum(layer_sizes)

    lattice_structure = N, input_index, output_index, layer_sizes
    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn, input_index, output_index

def inference_func(y, Y, input_index, output_index):
    return jnp.mean(jnp.sin(y[:, output_index]).argmax(axis=1) == Y)

def get_layer_sizes(L):
    ls = []
    for k in range(L):
        ls.append(width)
    return ls


# In[8]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_N=6/"
L_list = [2,3,4,5,6,8,10,15]

def get_pls(task_name):
    pl_train_dict = {}
    pl_test_dict = {}
    for L in L_list:
        
        layer_sizes = get_layer_sizes(L)
        nn, input_index, output_index = get_nn(layer_sizes)
        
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

    save_list("ppl_pl_el_train_{0}".format(task_name), pl_train_dict)
    save_list("ppl_pl_el_test_{0}".format(task_name), pl_test_dict)


get_pls("el")


# In[ ]:


1 * 100 * 8 * 4


# In[ ]:




