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

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")

sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

import jax.numpy as jnp
from functools import partial

#======================Define Networks and Grad Methods===================
class Tangent_NN(fm.Network):
    @partial(jax.jit, static_argnames=['self'])
    def free_evolution(self, y0, target, params):
        return self.thermalize_network(y0, target, 0, params)
    
    @partial(jax.jit, static_argnames=['self'])
    def total_tangent_force(self, t, y, tF, beta, params):
        # Calculate total force for single piece of data
        return self.internal_force(y, params) + beta * tF
    
    def single_nudge_run(self, y0, target, beta, params):
        t_span = [0, self.runtime]
        
        tF = self.external_force(y0, target, params)
        
        odefunc = lambda t, y0, args: self.total_tangent_force(t, y0, tF, beta, params)
        eqs = diffrax.ODETerm(odefunc)
        
        # Use 4th Runge Kutta
        solver = diffrax.Tsit5()
        
        #Use 5th Kvaerno for stiff case
        #solver = diffrax.Kvaerno4()
        
        stepsize_controller = diffrax.PIDController(rtol = self.rtol, atol = self.atol)
        #t = diffrax.SaveAt(ts=saveat)

        # Solve the ODE
        solution = diffrax.diffeqsolve(eqs, solver, t0=t_span[0], t1=t_span[1], dt0 = None, y0=y0,
                                stepsize_controller=stepsize_controller, max_steps=10000000)
        
        L = len(solution.ts)
        y = solution.ys[L-1,:]
        del solution

        return y
    
    @partial(jax.jit, static_argnames=['self'])
    def nudge_evolution(self, y0, target, beta, params):
        run_func = lambda y0, target: self.single_nudge_run(y0, target, beta, params)
        y = jax.vmap(run_func, (0,0))(y0, target)
        return y


class NN_Square_Lattice(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), optimizer=None, network_type='general XY', 
                 structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0],[2,0],[0,2]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, 
                         opt_params, run_params, optimizer, 
                         network_type, structure_name, translation)
        
    def coupling(self, y):
        # This calculate the couplings of y with clarified lattice structure
        # y: configuration of the system
        # v: specific corellation
        N_row, N_col = self.network_structure[3]
        coupling_left = self.m_coup(y, jnp.roll(y,shift=[0,-1], axis=(0,1)))[:, 0:N_col-1]
        coupling_up = self.m_coup(y, jnp.roll(y,shift=[-1,0], axis=(0,1)))[0:N_row-1, :]
        coupling_left2 = self.m_coup(y, jnp.roll(y,shift=[0,-2], axis=(0,1)))[:, 0:N_col-2]
        coupling_up2 = self.m_coup(y, jnp.roll(y,shift=[-2,0], axis=(0,1)))[0:N_row-2, :]
        return coupling_left, coupling_up, coupling_left2, coupling_up2

    
    
class Tangent_Square_Lattice(fm.Square_Lattice, Tangent_NN):
    pass

class Tangent_Triangular_Lattice(fm.Triangular_Lattice, Tangent_NN):
    pass

class Tangent_NN_SQL(NN_Square_Lattice, Tangent_NN):
    pass

#============================Methods to Attain Gradient========================
class Tangent_EP_grad(grad.EP_grad):
    def get_params_gradient(self, y0, target, nn:Tangent_NN, network_params):
        # Get free equilibrium
        #run_func = jax.jit(lambda y0, target, beta: self.run_network(y0, target, nn, network_params, beta))
        #free_equi = run_func(y0, target, 0)
        #nudge_equi = run_func(free_equi, target, beta)
        N_data = target.shape[0]
        N_params = sum(jax.tree_util.tree_leaves(jax.tree_util.tree_map(jnp.size, network_params)))
        
        mean_fun = lambda x: jnp.mean(x, axis=0)
        sum_func = lambda x: jnp.sum(x, axis=0)
        mean_divide_func = lambda x: jnp.divide(x, N_data)
        zero_func = lambda x: jnp.multiply(x, 0)
        
        t0 = time.time()
        free_equi = nn.free_evolution(y0, target, network_params)
        t1 = time.time()
        
        nudge_equi = nn.nudge_evolution(free_equi, target, self.beta, network_params)
        
        
        dEdParams_free = nn.params_derivative(free_equi[0,:], network_params)
        dEdParams_nudge = nn.params_derivative(nudge_equi[0,:], network_params)

        for k in range(1, N_data):
            dEdParams_free = jax.tree_util.tree_map(jnp.add, dEdParams_free, nn.params_derivative(free_equi[k,:], network_params))
            dEdParams_nudge = jax.tree_util.tree_map(jnp.add, dEdParams_nudge, nn.params_derivative(nudge_equi[k,:], network_params))
        
        mean_func = lambda x: jnp.divide(x, N_data)
        mean_dEdParams_free = jax.tree_util.tree_map(mean_func, dEdParams_free)
        mean_dEdParams_nudge = jax.tree_util.tree_map(mean_func, dEdParams_nudge)
        
        gradient = jax.tree_util.tree_map(jnp.subtract, mean_dEdParams_nudge, mean_dEdParams_free)
        
        cost = jax.vmap(nn.distance_function, (0, 0, None))(free_equi, target, network_params)
        del free_equi, nudge_equi
        
        return jnp.mean(cost), jax.tree_util.tree_map(self.devided_by_beta, gradient)
    
    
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
    
    def vtrain(self, N_epoch, learning_rate, input_data, target, show_process = False, dynamical_save = False, suffix = "",  directory="./"):
        running_params = self.network_params_0
        #paramsL = [running_params]
        #costL = []
        print(self.nn)
        dir_cost, dir_params = "costL_"+suffix, "paramsL_"+suffix
        
        self.create_folder(dir_cost)
        self.create_folder(dir_params)
        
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
            
            if (k+1)%10==0: 
                save_list(directory + "/" + dir_params + "/params_{0}-{1}".format(k//10*10, k), paramsL)
                del paramsL
                paramsL = []
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return np.asarray(costL)

