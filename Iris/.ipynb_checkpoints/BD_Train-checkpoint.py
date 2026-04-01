import jax
import jax.numpy as jnp

import diffrax
import optax

import numpy as np
import matplotlib.pyplot as plt

import time
import pickle
import os
import sys
import shutil

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")

sys.path.append("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove("/zeropoint/u/qinwang/notebooks/Lattice_and_Graph")

import jax.numpy as jnp
from functools import partial

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

    
    
#=====================Methods of Training==============
class BigDataGD(train.gradient_descent):
    def create_folder(self, nf):
        if os.path.exists(nf) and os.path.isdir(nf):
            shutil.rmtree(nf)
        os.mkdir(nf)

    def train(self, N_epoch, learning_rate, input_data, target, show_process = False, dynamical_save = False, suffix = ""):
        running_params = self.network_params_0
        #paramsL = [running_params]
        #costL = []
        
        dir_cost, dir_params = "costL_"+suffix, "paramsL_"+suffix
        
        self.create_folder(dir_cost)
        self.create_folder(dir_params)
        
        for k in range(0, N_epoch):
            #grad_args = input_data, target, self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init
            t0 = time.time()
            cost, params_g = self.grad_method.grad_func(input_data, target, self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init)
            t1 = time.time()
            running_params = self.optimize_step(running_params, params_g, learning_rate)
            t2 = time.time()
            
            #paramsL.append(running_params)
            #costL.append(cost)
            
            jnp.savez(dir_cost + "/cost_{0}.npy".format(k), cost)
            jnp.savez(dir_params + "/params_{0}.npz".format(k), running_params)
            #save_list(dir_cost + "/cost_{0}".format(k), cost)
            #save_list(dir_params + "/params_{0}".format(k), running_params)
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return 0
    
    def vtrain(self, N_epoch, learning_rate, input_data, target, show_process = False, dynamical_save = False, suffix = "",  directory="./", N_save=10):
        running_params = self.network_params_0
        #paramsL = [running_params]
        #costL = []
        dir_cost, dir_params = "costL_"+suffix, "paramsL_"+suffix
        print(dir_params)
        self.create_folder(directory + '/' + dir_params)
        
        paramsL = [running_params]
        costL = []
        
        for k in range(0, N_epoch):
            #grad_args = input_data, target, self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init
            t0 = time.time()
            cost, params_g = jax.vmap(self.grad_method.grad_func, (None,None,None,0,None,None))(input_data, target, self.nn, running_params, 
                                                                                                self.grad_method.batch_size, self.grad_method.M_init)
            t1 = time.time()
            running_params = jax.vmap(self.optimize_step, (0,0,None))(running_params, params_g, learning_rate)
            t2 = time.time()
            
            paramsL.append(running_params)
            costL.append(cost)
            
            if (k+1)%N_save==0: 
                save_list(directory + "/" + dir_params + "/params_{0}-{1}".format(k//N_save*N_save, k), paramsL)
                del paramsL
                paramsL = []
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return np.asarray(costL)

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#===============================================================Perturbations=============================================================================
    