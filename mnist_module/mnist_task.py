#!/usr/bin/env python
# coding: utf-8


import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import jax.scipy as jsp

import optax
import diffrax
import jaxopt

import time
import pickle


# In[6]:

import sys
import EPFlax
from EPFlax import model as lm
from EPFlax import grad
from EPFlax import train

import gc


# Loading data from MNIST

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

directory = "/zeropoint/u/qinwang/notebooks/EP/MNIST_proj/"

sorted_train_data = load_data(directory + "sorted_train_data")
sorted_train_target = load_data(directory + "sorted_train_target")
sorted_test_data = load_data(directory + "sorted_test_data")
sorted_test_target = load_data(directory + "sorted_test_target")


# In[59]:


train_data = np.concatenate(sorted_train_data)
train_target = np.concatenate(sorted_train_target)
test_data = np.concatenate(sorted_test_data)
test_target = np.concatenate(sorted_test_target)

# Define training task for MNIST

class Mnist_epoch_task(train.Moment_gradient_descent):
    
    def separate_data(self, rng, data, target, batch_size):
        N_data = data.shape[0]
        N_set = N_data // batch_size
        perm_ind = jax.random.permutation(rng, N_data)
        
        data_shape = N_set, batch_size, 1, 28, 28
        target_shape = N_set, batch_size, 10
        data_batch = data[perm_ind][0 : N_set * batch_size].reshape(data_shape)
        target_batch = target[perm_ind][0 : N_set * batch_size].reshape(target_shape)
        
        return data_batch, target_batch
        
    
    def train_epoch(self, learning_rate, batch_size, input_data, target, costL, running_params, last_grad, r = 0.9, show_process = False, dynamical_save = False, suffix = None):
        rng = jax.random.key(0)
        data_batch, target_batch = self.separate_data(rng, input_data, target, batch_size)
        N_set = data_batch.shape[0]
        
        for k in range(0, N_set):
            t0 = time.time()
            cost, params_g = self.grad_method.grad_func(data_batch[k,...], target_batch[k,...], self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init)
            t1 = time.time()
            last_grad, running_params = self.optimize_step(running_params, params_g, learning_rate, last_grad, r)
            t2 = time.time()
            
            costL.append(cost)
            n = gc.collect()
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1, "fragment:", n)
            
            '''    
            if dynamical_save:
                with open("costL_{0}".format(suffix), 'wb') as f2:
                    pickle.dump(costL, f2)
            '''
    
        return running_params, costL, last_grad
    
    def train(self, N_epoch, learning_rate, batch_size, input_data, target, r = 0.9, show_process = False, dynamical_save = False, suffix = None):
        running_params = self.network_params_0
        costL = []
        paramsL = [running_params]
        
        test_y, inference_res, performance = self.test_network(running_params)
        
        test_y_L = [test_y]
        inference_res_L = [inference_res]
        performance_L = [performance]
        
        print("Start training. Test performance = {0}".format(performance))
        
        def zero_func(x): return 0. * x
        
        last_grad = jax.tree_map(zero_func, running_params)
        
        for k in range(0, N_epoch):
            t0 = time.time()
            running_params, costL, last_grad = self.train_epoch(learning_rate, batch_size, input_data, target, costL, running_params, last_grad, r, show_process, dynamical_save, suffix)
            t1 = time.time()
            
            test_y, inference_res, performance = self.test_network(running_params)
        
            test_y_L.append(test_y)
            inference_res_L.append(inference_res)
            performance_L.append(performance)
            paramsL.append(running_params)
            
            if dynamical_save:
                with open("test_y_L_{0}".format(suffix), 'wb') as f1:
                    pickle.dump(test_y_L, f1)
                with open("inference_res_L_{0}".format(suffix), 'wb') as f2:
                    pickle.dump(inference_res_L, f2)
                with open("performance_L_{0}".format(suffix), 'wb') as f3:
                    pickle.dump(performance_L, f3)
                with open("paramsL_{0}".format(suffix), 'wb') as f4:
                    pickle.dump(paramsL, f4)
            
            print("The {0}th epoch done. Time consumution = {1}. Test performance = {2}".format(k, t1-t0, performance))
            
        return costL, paramsL
    
    def test_network(self, network_params):
        N = self.nn.N
        all_test_data = np.concatenate(sorted_test_data)
        all_test_target = np.concatenate(sorted_test_target)
        
        ltest_data = all_test_data.reshape(10, 1000, 1, 28, 28)
        ltest_target = all_test_target.reshape(10, 1000, 10)

        y_out = []
        for k in range(0, 10):
            y0 = self.nn.get_initial_state(ltest_data[k])
            y = self.nn.thermalize_network(y0, ltest_target[k,...], 0., network_params)
            y_out.append(y[self.nn.output_name])
        y = np.concatenate(y_out)

        res = jnp.argmax(jnp.sin(y), axis=1)
        correct_res = jnp.argmax(jnp.sin(all_test_target), axis=1)

        inference_res = res==correct_res
        performance = np.mean(inference_res)

        return y, inference_res, performance
    

# Use layerwise updating
    
class Lmgd_mnist_epoch_task(train.Layerwise_mgd, Mnist_epoch_task):
    
    def train(self, N_epoch, learning_rate, batch_size, input_data, target, r = 0.9, show_process = False, dynamical_save = False, suffix = None):
        running_params = self.network_params_0
        costL = []
        paramsL = [running_params]
        
        test_y, inference_res, performance = self.test_network(running_params)
        
        test_y_L = [test_y]
        inference_res_L = [inference_res]
        performance_L = [performance]
        
        print("Start training. Test performance = {0}".format(performance))
        
        def zero_func(x): return 0. * x
        
        last_grad = jax.tree_map(zero_func, running_params)
        
        for k in range(0, N_epoch):
            t0 = time.time()
            running_params, costL, last_grad = self.train_epoch(learning_rate, batch_size, input_data, target, costL, running_params, last_grad, r, show_process, dynamical_save, suffix)
            t1 = time.time()
            
            test_y, inference_res, performance = self.test_network(running_params)
        
            test_y_L.append(test_y)
            inference_res_L.append(inference_res)
            performance_L.append(performance)
            paramsL.append(running_params)
            
            if dynamical_save:
                with open("test_y_L_{0}".format(suffix), 'wb') as f1:
                    pickle.dump(test_y_L, f1)
                with open("inference_res_L_{0}".format(suffix), 'wb') as f2:
                    pickle.dump(inference_res_L, f2)
                with open("performance_L_{0}".format(suffix), 'wb') as f3:
                    pickle.dump(performance_L, f3)
                with open("paramsL_{0}".format(suffix), 'wb') as f4:
                    pickle.dump(paramsL, f4)
            
            print("The {0}th epoch done. Time consumution = {1}. Test performance = {2}".format(k, t1-t0, performance))
            
        return costL, paramsL
    
