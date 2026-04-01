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
import EPFlax.EPFlat
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import grad
from EPFlax.EPFlat import train
sys.path.remove('/zeropoint/u/qinwang/notebooks/Lattice_and_Graph')


import lattices


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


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


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

LW = 2
lattice_shape = [5, LW]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [2,0], [3,0], [4,0]], dtype=jnp.int32)
output_index = jnp.asarray([[1,lattice_shape[1]-1],[2,lattice_shape[1]-1],[3,lattice_shape[1]-1]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

#nn_module = fm.Square_Lattice
#nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
nn_sq = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_3nsq = lattices.NNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_p3nsq = lattices.P3N_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_4nsq = lattices.NNNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)


# In[4]:


fig, ax = plt.subplots(1,4, figsize=(10,2))
L = 2
ax[0].plot(load_data("pipeline_1/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_1/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_1/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_1/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 3
ax[1].plot(load_data("pipeline_1/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_1/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_1/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_1/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 4
ax[2].plot(load_data("pipeline_1/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_1/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_1/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_1/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 5
ax[3].plot(load_data("pipeline_1/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_1/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_1/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_1/costL_L={0}_4NSQ".format(L)).mean(axis=1))


# In[5]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_1/"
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


# In[6]:


def inference_func(y, Y):
    return jnp.mean(jnp.sin(y[:, output_index[:,0], output_index[:,1]]).argmax(axis=1) == Y)


# In[7]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_1/"
pl_sq = []
pl_3nsq = []
pl_p3nsq = []
pl_4nsq = []
for k in np.arange(0, 5000, 100):
    t0 = time.time()
    v_params = load_params(k, "L={0}_SQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_sq.get_initial_state(input_data)
    y = jax.vmap(nn_sq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_sq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_3NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_3nsq.get_initial_state(input_data)
    y = jax.vmap(nn_3nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_3nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_P3NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_p3nsq.get_initial_state(input_data)
    y = jax.vmap(nn_p3nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_p3nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_4NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_4nsq.get_initial_state(input_data)
    y = jax.vmap(nn_4nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_4nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    t1 = time.time()
    
    print(k, t1-t0, pl_4nsq[-1][0])
    


# In[ ]:


plt.plot(np.arange(0, 5000, 100), np.asarray(pl_sq).mean(axis=1), label="SQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_3nsq).mean(axis=1), label="3NSQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_p3nsq).mean(axis=1), label="P3NSQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_4nsq).mean(axis=1), label="4NSQ")

plt.legend()
plt.savefig("pp1_L={0}.pdf".format(lattice_shape[1]))
plt.savefig("pp1_L={0}.png".format(lattice_shape[1]))


# In[ ]:





# In[ ]:


fig, ax = plt.subplots(1,4, figsize=(10,2))
L = 2
ax[0].plot(load_data("pipeline_2/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_2/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_2/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[0].plot(load_data("pipeline_2/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 3
ax[1].plot(load_data("pipeline_2/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_2/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_2/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[1].plot(load_data("pipeline_2/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 4
ax[2].plot(load_data("pipeline_2/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_2/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_2/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[2].plot(load_data("pipeline_2/costL_L={0}_4NSQ".format(L)).mean(axis=1))

L = 5
ax[3].plot(load_data("pipeline_2/costL_L={0}_SQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_2/costL_L={0}_3NSQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_2/costL_L={0}_P3NSQ".format(L)).mean(axis=1))
ax[3].plot(load_data("pipeline_2/costL_L={0}_4NSQ".format(L)).mean(axis=1))


# In[ ]:


lattice_shape = [9,LW]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,0], [3,0], [5,0], [7,0]], dtype=jnp.int32)
output_index = jnp.asarray([[2,lattice_shape[1]-1],[4,lattice_shape[1]-1],[6,lattice_shape[1]-1]], dtype=jnp.int32)

lattice_structure = N, input_index, output_index, lattice_shape

nn_sq = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_3nsq = lattices.NNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_p3nsq = lattices.P3N_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
nn_4nsq = lattices.NNNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)


# In[ ]:


load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/Iris/pipeline_2/"
pl_sq = []
pl_3nsq = []
pl_p3nsq = []
pl_4nsq = []
for k in np.arange(0, 5000, 100):
    t0 = time.time()
    v_params = load_params(k, "L={0}_SQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_sq.get_initial_state(input_data)
    y = jax.vmap(nn_sq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_sq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_3NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_3nsq.get_initial_state(input_data)
    y = jax.vmap(nn_3nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_3nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_P3NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_p3nsq.get_initial_state(input_data)
    y = jax.vmap(nn_p3nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_p3nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    
    v_params = load_params(k, "L={0}_4NSQ".format(lattice_shape[1]), load_dir)
    #params = extract_vtree(0, v_params)
    y0 = nn_4nsq.get_initial_state(input_data)
    y = jax.vmap(nn_4nsq.thermalize_network, (None, None, None, 0))(y0, target, 0., v_params)
    pl_4nsq.append(jax.vmap(inference_func, (0,None))(y, Y))
    t1 = time.time()
    
    print(k, t1-t0, pl_4nsq[-1][0])
    


# In[ ]:


plt.plot(np.arange(0, 5000, 100), np.asarray(pl_sq).mean(axis=1), label="SQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_3nsq).mean(axis=1), label="3NSQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_p3nsq).mean(axis=1), label="P3NSQ")
plt.plot(np.arange(0, 5000, 100), np.asarray(pl_4nsq).mean(axis=1), label="4NSQ")

plt.legend()
plt.savefig("pp2_L={0}.pdf".format(lattice_shape[1]))
plt.savefig("pp2_L={0}.png".format(lattice_shape[1]))


# In[ ]:




