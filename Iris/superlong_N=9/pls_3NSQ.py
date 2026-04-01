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


all_train_inds = {"SQ": get_numbers("[17  5  3 32 29 44 30 14 19 23 18 41 43 12 33 31 48 22  7 20  9 46 25  1 35  4 13 36 40 24 16 10 45 21  2 38 47 27  8 11]"),
              "3NSQ": get_numbers("[ 5 45 43  4 17  6  1 34 36  8 11  9 46 18 31 28 19 14 37 29 44 16 49 24 33 15 32 40 26 38 23 21 35 48 42  7 20 30  2 13]"), 
              "P3NSQ": get_numbers("[30 17 32 48  8 28 33 46 37  7 43 47 11  1 18  6 23  5 19 27 42 31  4 39 21  9 34 41 38 44 29 45  3 10 20 22 14 16 40 24]"), 
              "4NSQ": get_numbers("[ 2 41 30 46 34 39 18 31 42  6 25 45 15 24  4 26  1 23 28 44 40 27 16 21 17  3 11 20  8 47 38 10 33  5 32 37 19 14 12 22]")}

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
    input_index = jnp.asarray([[1,0], [3,0], [5,0], [7,0]], dtype=jnp.int32)
    output_index = jnp.asarray([[2,lattice_shape[1]-1],[4,lattice_shape[1]-1],[6,lattice_shape[1]-1]], dtype=jnp.int32)

    optimizer = optax.adamax(0.01)

    lattice_structure = N, input_index, output_index, lattice_shape

    nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)
    return nn, lattice_shape, input_index, output_index

def inference_func(y, Y, input_index, output_index):
    return jnp.mean(jnp.sin(y[:, output_index[:,0], output_index[:,1]]).argmax(axis=1) == Y)


# In[6]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_N=9/"
L_list = [10,15]

def get_pls(task_name):
    pl_train_dict = {}
    pl_test_dict = {}
    for L in L_list:
        nn, lattice_shape, input_index, output_index = generate_network([9,L], nn_modules[task_name])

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
        for k in np.arange(0, 100000, 100):
            if k ==100000:
                k=k-1
            t0 = time.time()
            y0 = nn.get_initial_state(test_input)
            v_params = load_params(k, "L={0}_{1}_long".format(L, task_name), load_dir)
            y = jax.vmap(nn.thermalize_network, (None, None, None, 0))(y0, test_target, 0., v_params)
            pl_test.append(jax.vmap(inference_func, (0,None,None,None))(y, Y_test, input_index, output_index))
            
            y0 = nn.get_initial_state(train_input)
            v_params = load_params(k, "L={0}_{1}_long".format(L, task_name), load_dir)
            y = jax.vmap(nn.thermalize_network, (None, None, None, 0))(y0, train_target, 0., v_params)
            pl_train.append(jax.vmap(inference_func, (0,None,None,None))(y, Y_train, input_index, output_index))
            
            t1 = time.time()
            print(k, t1-t0, pl_train[-1][0], pl_test[-1][0])
            
        pl_train_dict.update({"L={0}_long".format(L): np.asarray(pl_train)})
        pl_test_dict.update({"L={0}_long".format(L): np.asarray(pl_test)})

    save_list("ppl_pl_train_{0}_long".format(task_name), pl_train_dict)
    save_list("ppl_pl_test_{0}_long".format(task_name), pl_test_dict)



# In[7]:


get_pls("3NSQ")


# In[ ]:




