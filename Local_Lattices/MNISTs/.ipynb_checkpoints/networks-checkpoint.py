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
from EPFlax import model
from EPFlax import grad, train
sys.path.remove(parent_directory)

from functools import partial


# In[2]:


class Local_2D(model.Denselayer):
    '''
    This defing a 2D layer with local coupling to the last layer
    '''
    
    def __init__(self, output_size, coup_func, bias_func, vecs, layer_type='conv2D'):
        # vecs: the vector of motion
        # vec = [m,n]: calculate \sum_{ij} y2_{i,j} * y1_{i+m, j+n}, y2 the current layer, y1 the former layer
        
        self.output_size = jnp.asarray([1, *output_size])
        self.layer_type = layer_type
        self.bias_func = bias_func
        self.coup_func = coup_func
        
        self.d0_coup = jax.grad(coup_func, 0)
        self.d1_coup = jax.grad(coup_func, 1)
        
        self.vd0_coup = jax.vmap(self.d0_coup, (None, 0))
        self.md0_coup = jax.vmap(self.vd0_coup, (0, None))
        
        self.vd1_coup = jax.vmap(self.d1_coup, (None, 0))
        self.md1_coup = jax.vmap(self.vd1_coup, (0, None))
        
        self.d0_bias = jax.grad(self.bias_func, 0)
        self.d1_bias = jax.grad(self.bias_func, 1)
        
        self.vd0_bias = jax.vmap(self.d0_bias, (0, 0))
        self.vd1_bias = jax.vmap(self.d1_bias, (0, 0))
        
        self.vbias = jax.vmap(self.bias_func, (0,0))
        self.vcoup = jax.vmap(self.coup_func, (None, 0))
        self.mcoup = jax.vmap(self.vcoup, (0, None))
        
        self.vecs = vecs
        
        self.output_channel = 1
        
    def compute_idx(self, vec):
        #print(self.input_size)
        return jnp.arange(0, self.input_size[1]-jnp.abs(vec[0])) + max(vec[0],0), jnp.arange(0, self.input_size[2]-jnp.abs(vec[1])) + max(vec[1],0)
    
        
    def get_layer_size(self, input_data, former_layer_type):
        self.former_layer_type = former_layer_type
        if former_layer_type == 'conv2D':
            self.input_size = input_data.shape
        else:
            raise ValueError("The input is not 2D")
        self.idxs = jax.tree_util.tree_map(self.compute_idx, self.vecs)
        return jnp.zeros(self.output_size), self.output_size, '{0}*{1}'.format(self.output_size[1], self.output_size[2])
    
    def coupling(self, y1, y2):
        
        def single_coupling(y1, y2, vec, idx):
            return -jnp.cos(y1-jnp.roll(y2, vec))[idx[0],:][:,idx[1]]
        
        return jax.tree_util.tree_map(lambda vec, idx: single_coupling(y1[0], y2[0], vec, idx), self.vecs, self.idxs)
    
    def get_init_params(self, rng):
        y1_test = jnp.zeros(self.input_size)
        y2_test = jnp.zeros(self.output_size)
        coupling_shape = self.coupling(y1_test, y2_test)
        
        rng_W, rng_bias = jax.random.split(rng)
        def get_random_params(coupling_shape):
            return jax.random.normal(rng_W, shape=coupling_shape.shape) / jnp.sqrt(coupling_shape.size)
        
        W = jax.tree_util.tree_map(get_random_params, coupling_shape)
        bias = jnp.asarray([jnp.zeros(self.output_size), jax.random.uniform(rng_bias, shape=self.output_size, minval=-jnp.pi, maxval=jnp.pi)])
            
        return {'weight': W, 'bias field': bias}
    
    def get_init_state(self, N_data):
        y0 = np.pi * 2 * (np.random.rand(N_data, *self.output_size) - 0.5)
        return y0
    
    def setup(self):
        if self.former_layer_type == 'conv2D':
            self.energy = self.energy_std
        else:
            raise ValueError("Incorrect input: the input layer is not 2D.")
    
    def energy_std(self, y1, params, y2):
        W = params['weight']
        bias = params['bias field']
        E0 = sum(jax.tree_util.tree_map(jnp.sum, jax.tree_util.tree_map(jnp.multiply, W, self.coupling(y1, y2))))
        E1 = - jnp.sum(bias[0] * jnp.cos(y2-bias[1]))
        
        return E0 + E1
    
    def force(self, y1, params, y2):
        #print(y1.shape, y2.shape)
        FF = -jax.grad(self.energy, 2)(y1, params, y2)
        BF = -jax.grad(self.energy, 0)(y1, params, y2)
        
        return FF, BF
    
    def get_layer_ratio(self, params, g_params):
        def replicate(tree, x): return x
        ratio = {}
        r = sum(jax.tree_util.tree_map(jnp.linalg.norm, params['weight']))/sum(jax.tree_util.tree_map(jnp.linalg.norm, g_params['weight']))
        rs = jax.tree_util.tree_map(lambda tree: replicate(tree, r), params['weight'])
        ratio.update({'weight': rs})
        ratio.update({'bias field': r})
        
        '''
        ratio.update({
            'bias field': jnp.sqrt(jnp.square(g_params['bias field'][:,0]) 
                                   + jnp.square(params['bias field'][:,0]) * jnp.square(g_params['bias field'][:,1])).sum()
        })
        '''
        return ratio

class IntraConnected_Layer:
    '''
    This is to define a layer with intra-layer connections
    '''
    def __init__(self, original:model.Layer):
        self.original = original
    
    '''
    def get_initial_state(self, input_data, seed=0):
        rng = jax.random.key(seed)
        N_data = input_data.shape[0]
        y0 = jax.random.uniform(rng, shape=(N_data, *self.network_structure[3]), minval=-jnp.pi, maxval=jnp.pi)
        return y0
    '''

    
    def get_init_params(self, rng):
        # Add the params of intralayer coupling to the origunal parameters
        return 0.
    
    def intra_energy(self, y, params):
        # Calculate the intra-layer energy 
        return 0.
    
    def energy(self, y1, params, y2):
        # rewrite the energy funtion. The output should be the sum of inter-layer couplings and intra-layer couplings
        return 0.
    
    def force(self, y1, params, y2):
        # Rewrite the force funtcion
        return 0.
    
    def __getattr__(self, name):
        # Delegate any undefined methods to the original class
        return getattr(self.original, name)
    
class Add_SQ_Lattice_Coupling(IntraConnected_Layer):
    def intra_coupling(self, y):
        # This calculate the couplings of y with square lattice structure
        # y: configuration of the system
        N_row, N_col = y.shape[0], y.shape[1]
        coupling_left = -jnp.cos(y - jnp.roll(y,shift=[0,-1], axis=(0,1)))[:, 0:N_col-1]
        coupling_up = -jnp.cos(y - jnp.roll(y,shift=[-1,0], axis=(0,1)))[0:N_row-1, :]
        return coupling_left, coupling_up
    
    def get_init_params(self, rng):
        key1, key2 = jax.random.split(rng)
        inter_params = self.original.get_init_params(key1)
        
        y_test = jnp.zeros(self.original.output_size[1:])
        coupling_shape = self.intra_coupling(y_test)
        def get_random_params(coupling_shape):
            return jax.random.normal(key2, shape=coupling_shape.shape) / jnp.sqrt(coupling_shape.size)
            
        W = jax.tree.map(get_random_params, coupling_shape)
            
        params = {'intra params': W, 'inter params': inter_params}
        return params
    
    def intra_energy(self, y, params):
        W = params['intra params']
        E0 = sum(jax.tree.map(jnp.sum, jax.tree.map(jnp.multiply, W, self.intra_coupling(y[0]))))
        
        return E0
    
    def energy(self, y1, params, y2):
        E_inter = self.original.energy(y1, params['inter params'], y2)
        E_intra = self.intra_energy(y2, params)
        return E_inter + E_intra
    
    def force(self, y1, params, y2):
        #print(y1.shape, y2.shape)
        FF = -jax.grad(self.energy, 2)(y1, params, y2)
        BF = -jax.grad(self.energy, 0)(y1, params, y2)
        
        return FF, BF
    
    def get_layer_ratio(self, params, g_params):
        def replicate(tree, x): return x
        ratio = {}
        weights = (params['intra params'], params['inter params']['weight'])
        g_weights = (g_params['intra params'], g_params['inter params']['weight'])
        r = sum(jax.tree_util.tree_leaves(jax.tree_util.tree_map(jnp.linalg.norm, weights)))/sum(jax.tree_util.tree_leaves(jax.tree_util.tree_map(jnp.linalg.norm, g_weights)))
        
        ratio = jax.tree_util.tree_map(lambda tree: replicate(tree, r), params)
        return ratio


# In[32]:

vecs_1x1 = tuple([jnp.asarray([0,0])])

vecs_3x3 = tuple(jnp.asarray([[-1,-1],[-1,0],[-1,1],
                        [0,-1],[0,0],[0,1],
                        [1,-1],[1,0],[1,1]]))

vecs_5x5 = tuple(jnp.asarray([[-2,-2],[-2,-1],[-2,0],[-2,1],[-2,2],
                              [-1,-2],[-1,-1],[-0,0],[-1,1],[-1,2],
                              [0,-2],[0,-1],[0,0],[0,1],[0,2],
                              [1,-2],[1,-1],[1,0],[1,1],[1,2],
                              [2,-2],[2,-1],[2,0],[2,1],[2,2]]))


# In[44]:


class LCL_0h(model.Module):
    def setup(self):
        def coup_func(x, y): return -jnp.cos(x-y)
        def bias_func(x, bias_params): return - bias_params[0] * jnp.cos(x - bias_params[1])
        self.input_type = 'conv2D'
        
        layer_params = 10, coup_func, bias_func
        self.l1 = model.Denselayer(*layer_params)
        
        self.layer_order = ['l1']
        self.output_name = self.layer_order[-1]


class LCL_1h3x3(model.Module):
    def setup(self):
        def coup_func(x, y): return -jnp.cos(x-y)
        def bias_func(x, bias_params): return - bias_params[0] * jnp.cos(x - bias_params[1])
        self.input_type = 'conv2D'
        
        output_size = jnp.asarray([28,28])        
        self.c1 = Local_2D(output_size, coup_func, bias_func, vecs_3x3)
        
        layer_params = 10, coup_func, bias_func
        self.l1 = model.Denselayer(*layer_params)
        
        self.layer_order = ['c1', 'l1']
        self.output_name = self.layer_order[-1]
        
        
class LCL_2h3x3(model.Module):
    def setup(self):
        def coup_func(x, y): return -jnp.cos(x-y)
        def bias_func(x, bias_params): return - bias_params[0] * jnp.cos(x - bias_params[1])
        self.input_type = 'conv2D'
        
        output_size = jnp.asarray([28,28])        
        self.c1 = Local_2D(output_size, coup_func, bias_func, vecs_3x3)
        
        output_size = jnp.asarray([28,28])        
        self.c2 = Local_2D(output_size, coup_func, bias_func, vecs_3x3)
        
        layer_params = 10, coup_func, bias_func
        self.l1 = model.Denselayer(*layer_params)
        
        self.layer_order = ['c1', 'c2', 'l1']
        self.output_name = self.layer_order[-1]
        
class LCL_SQ_1h3x3(model.Module):
    def setup(self):
        def coup_func(x, y): return -jnp.cos(x-y)
        def bias_func(x, bias_params): return - bias_params[0] * jnp.cos(x - bias_params[1])
        self.input_type = 'conv2D'
        
        output_size = jnp.asarray([28,28])        
        self.c1 =  Add_SQ_Lattice_Coupling(Local_2D(output_size, coup_func, bias_func, vecs_3x3))
        
        layer_params = 10, coup_func, bias_func
        self.l1 = model.Denselayer(*layer_params)
        
        self.layer_order = ['c1', 'l1']
        self.output_name = self.layer_order[-1]
        
class LCL_1h5x5(model.Module):
    def setup(self):
        def coup_func(x, y): return -jnp.cos(x-y)
        def bias_func(x, bias_params): return - bias_params[0] * jnp.cos(x - bias_params[1])
        self.input_type = 'conv2D'
        
        output_size = jnp.asarray([28,28])        
        self.c1 =  Local_2D(output_size, coup_func, bias_func, vecs_5x5)
        
        layer_params = 10, coup_func, bias_func
        self.l1 = model.Denselayer(*layer_params)
        
        self.layer_order = ['c1', 'l1']
        self.output_name = self.layer_order[-1]