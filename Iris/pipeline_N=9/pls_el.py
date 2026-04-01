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


all_train_inds = {"SQ": get_numbers("[42  1 26 38  6 13 46 20 27 16 30 49 37 35 12 31 25 10 17  2 44 11 24  8 32 41 40  7 48 29 23 22 34 36 43  3 19 14 33 45]"),
              "3NSQ": get_numbers("[29 44 36 33 23 15 10 11 48 40 16 49 14  6 35 24 13 30  2 32 38 42 28  1 47  5 46  9 43 21 20 39 31 12 34  4 26 22 41 27]"), 
              "P3NSQ": get_numbers("[17  1 24 47 45 26 22  8  3 20  9  6 19 10 12 40 34 14 43  7 16 30 46 11 32 48 37 25 49 31  5 21  4 27 44 33 35 28 41 29]"), 
              "4NSQ": get_numbers("[ 5  7 25 14 36 28 10 18 24  6 20 34 21 13 35 16 23 38 44 30  1  8 15 19 29 26 39 31  2  3 42 22 49 48 17 12 46 40 43 45]"),
                 "el": get_numbers("[12 41 32 14  2  1 24 22 43 39 20 30  8 46 33 47 23  4  9 10 28 45 40 48 6 49 18  5 36 16 29 38 27 44 35 34 26 21  3 37]")}

nn_modules = {"SQ": fm.General_XY_Network, 
             "3NSQ": fm.General_XY_Network, 
             "P3NSQ": fm.General_XY_Network, 
             "4NSQ": fm.General_XY_Network,}

Nl = {"SQ": {2:9, 3:11, 4:13, 5:15, 6:16, 8:19, 10:21, 15:26},
      "3NSQ": {2:12, 3:15, 4:18, 5:20, 6:23, 8:27, 10:31, 15:38}, 
      "P3NSQ": {2:12, 3:16, 4:19, 5:21, 6:23, 8:27, 10:31, 15:38},
      "4NSQ":{2:13, 3:17, 4:20, 5:23, 6:26, 8:31, 10:35, 15:44}}


# In[7]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))


width = 9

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


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_N=9/"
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




