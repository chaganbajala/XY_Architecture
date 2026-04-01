import numpy as np

import jax
import jax.numpy as jnp

import diffrax, optax

import time
import pickle


# In[2]:


import os
import shutil
import sys

# Get the parent directory
current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)

sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

def get_tuple_terms(xl, k):
    return tuple((x[k] for x in xl))


# In[4]:


import jax.numpy as jnp
from functools import partial

class square_lattice_with_global_nodes(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), 
                 optimizer=None, network_type='general XY', structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, opt_params, run_params, optimizer, network_type, structure_name, translation)
        self.N_global = 0
        
    def set_global_bodes(self, N):
        if N==0:
            raise ValueError("Number of global connected nodes should be larger than 0!")
        self.N_global = N
    
    def get_initial_state(self, input_data):
        y_lattice = super().get_initial_state(input_data)
        if self.N_global==0:
            raise ValueError("Number of global connected nodes should be larger than 0!")
        else:
            y_global = jnp.asarray((np.random.rand(input_data.shape[0], self.N_global)-0.5) * 2 * np.pi)
            return y_lattice, y_global
        
    def get_initial_params(self, seed=None):
        params_lattice = super().get_initial_params(seed)
        if self.N_global==0:
            return params_lattice
        else:
            params_global = np.zeros([self.N_global, *self.network_structure[-1]]), np.asarray([np.zeros(self.N_global), (np.random.rand(self.N_global)-0.5)*2*np.pi])
            return params_lattice, params_global
        
    def internal_energy(self, y, network_params):
        y_lattice, y_global = y
        params_lattice, params_global = network_params
        W_global, bias_global = params_global
        E_lattice = super().internal_energy(y_lattice, params_lattice)
        dy_lg = jax.vmap(jnp.subtract, (None, 0))(y_lattice, y_global)
        E_lg = -jnp.sum(W_global*jnp.cos(dy_lg)) - jnp.sum(bias_global[0] * jnp.cos(y_global-bias_global[1]))
        
        return E_lattice + E_lg
    
    def internal_force(self, y, network_params):
        F_lattice, F_global = jax.grad(self.internal_energy, 0)(y, network_params)
        return -F_lattice * self.input_mask, -F_global
    
    def external_energy(self, y, target, network_params):
        y_lattice, y_global = y
        params_lattice, params_global = network_params
        return super().external_energy(y_lattice, target, params_lattice)
    
    def external_force(self, y, target, network_params):
        F_lattice, F_global = jax.grad(self.external_energy, 0)(y, target, network_params)
        return -F_lattice, -F_global
    
    def add_func(self, x, y, beta):
        return x + beta*y
    
    @partial(jax.jit, static_argnames=['self'])
    def total_force(self, t, y, target, beta, params):
        # Calculate total force for single piece of data
        #F = self.internal_force(y, params) + beta * self.external_force(y, target, params)
        return jax.tree_map(lambda x,y: self.add_func(x, y, beta), self.internal_force(y, params), self.external_force(y, target, params))
    
    def single_run_func(self, y0, target, beta, params):
        # Find equilibrium for single piece of data
        
        t_span = [0, self.runtime]
        
        odefunc = lambda t, y0, args: self.total_force(t, y0, target, beta, params)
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

        return jax.tree_map(jnp.concatenate, solution.ys)
    
    def distance_function(self, y, target, network_params):
        #W, bias = network_params
        y_lattice, y_global = y
        params_lattice, params_global = network_params
        return super().distance_function(y_lattice, target, params_lattice)
    
    @partial(jax.jit, static_argnames=['self'])
    def pmap_thermalize_ode(self, y0, target, beta, params):
        devices = jax.devices()
        N_devices = len(devices)
        N_data = y0[0].shape[0]
        N_rem = N_data % N_devices

        y0_run, target_run = self.pad_data(y0, target, N_devices)

        params_run = self.tree_expand(params, N_devices)
        beta_run = self.tree_expand(beta, N_devices)

        #print(y0_run.shape, params[0].shape)
        res = jax.pmap(self.thermalize_network_ode)(y0_run, target_run, beta_run, params_run)
        y_run = jax.tree.map(jnp.concatenate, res)
        return get_tuple_terms(y_run, jnp.arange(0,N_data))

class square_lattice_with_side_knot(fm.Square_Lattice):
    def __init__(self, network_structure, coup_func, bias_func, cost_func, 
                 opt_params=(0.001, 1000), run_params=(100, 0.001, 0.000001), 
                 optimizer=None, network_type='general XY', structure_name='suqare lattice', translation=jnp.asarray([[0,1],[1,0]])):
        super().__init__(network_structure, coup_func, bias_func, cost_func, opt_params, run_params, optimizer, network_type, structure_name, translation)
        
        self.set_lateral_nodes()
        
    def set_lateral_nodes(self):
        self.N_row, self.N_col = self.network_structure[-1]
    
    def get_lateral_params(self, seed=None):
        if seed==None:
            W_row = np.zeros([self.N_row, self.N_col])
            bias_row = np.asarray([np.zeros(self.N_row), (np.random.rand(self.N_row)-0.5)*2*np.pi])
            W_col = np.zeros([self.N_col, self.N_row])
            bias_col = np.asarray([np.zeros(self.N_col), (np.random.rand(self.N_col)-0.5)*2*np.pi])
            return (W_row, bias_row), (W_col, bias_col)
        else:
            rng = jax.random.PRNGKey(seed)
            W_row = jnp.zeros([self.N_row, self.N_col])
            bias_row = jnp.asarray([jnp.zeros(self.N_row), jax.random.uniform(rng, shape=(self.N_row,), minval=-jnp.pi, maxval=jnp.pi)])
            W_col = jnp.zeros([self.N_col, self.N_row])
            bias_col = jnp.asarray([jnp.zeros(self.N_col), jax.random.uniform(rng, shape=(self.N_col,), minval=-jnp.pi, maxval=jnp.pi)])
            return (W_row, bias_row), (W_col, bias_col)
    
    def get_initial_params(self, seed=None):
        params_lattice = super().get_initial_params(seed)
        params_lateral = self.get_lateral_params(seed)
        return params_lattice, params_lateral
    
    def get_initial_state(self, input_data):
        y_lattice = super().get_initial_state(input_data)
        y_row = (np.random.rand(input_data.shape[0], self.N_row) - 0.5)*2*np.pi
        y_col = (np.random.rand(input_data.shape[0], self.N_col) - 0.5)*2*np.pi
        return y_lattice, y_row, y_col
    
    def internal_energy(self, y, network_params):
        y_lattice, y_row, y_col = y
        params_lattice, params_cor = network_params
        params_row, params_col = params_cor
        E_lattice = super().internal_energy(y_lattice, params_lattice)
        
        dy_row = jax.vmap(jnp.subtract, (0, 0))(y_lattice, y_row)
        dy_col = jax.vmap(jnp.subtract, (1, 0))(y_lattice, y_col)
        
        W_row, bias_row = params_row
        E_row = -jnp.sum(W_row*jnp.cos(dy_row)) - jnp.sum(bias_row[0]*jnp.cos(y_row-bias_row[1]))
        
        W_col, bias_col = params_col
        E_col = -jnp.sum(W_col*jnp.cos(dy_col)) - jnp.sum(bias_col[0]*jnp.cos(y_col-bias_col[1]))
        
        return E_lattice + E_row + E_col
    
    def internal_force(self, y, network_params):
        F_lattice, F_row, F_col = jax.grad(self.internal_energy, argnums=0)(y, network_params)
        return -F_lattice*self.input_mask, -F_row, -F_col
    
    def external_energy(self, y, target, network_params):
        y_lattice, y_row, y_col = y
        params_lattice, params_cor = network_params
        return super().external_energy(y_lattice, target, params_lattice)
    
    def external_force(self, y, target, network_params):
        F_lattice, F_row, F_col = jax.grad(self.external_energy, 0)(y, target, network_params)
        return -F_lattice, -F_row, -F_col
    
    def distance_function(self, y, target, network_params):
        #W, bias = network_params
        y_lattice, y_row, y_col = y
        params_lattice, params_cor = network_params
        return super().distance_function(y_lattice, target, params_lattice)
    
    @staticmethod
    def add_func(x, y, beta):
        return x + beta*y
    
    @partial(jax.jit, static_argnames=['self'])
    def total_force(self, t, y, target, beta, params):
        # Calculate total force for single piece of data
        #F = self.internal_force(y, params) + beta * self.external_force(y, target, params)
        return jax.tree_map(lambda x,y: self.add_func(x, y, beta), self.internal_force(y, params), self.external_force(y, target, params))
    
    def single_run_func(self, y0, target, beta, params):
        # Find equilibrium for single piece of data
        
        t_span = [0, self.runtime]
        
        odefunc = lambda t, y0, args: self.total_force(t, y0, target, beta, params)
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

        return jax.tree_map(jnp.concatenate, solution.ys)
    
    

class EP_grad(grad.EP_grad):
    @staticmethod
    def get_tuple_terms(xl, k):
        return tuple((x[k] for x in xl))
    
    def get_params_gradient(self, y0, target, nn, network_params):
        # Get free equilibrium
        #run_func = jax.jit(lambda y0, target, beta: self.run_network(y0, target, nn, network_params, beta))
        #free_equi = run_func(y0, target, 0)
        #nudge_equi = run_func(free_equi, target, beta)
        N_data = target.shape[0]
        N_params = sum(jax.tree_util.tree_leaves(jax.tree_map(jnp.size, network_params)))
        
        mean_fun = lambda x: jnp.mean(x, axis=0)
        sum_func = lambda x: jnp.sum(x, axis=0)
        mean_divide_func = lambda x: jnp.divide(x, N_data)
        zero_func = lambda x: jnp.multiply(x, 0)
        
        t0 = time.time()
        free_equi = nn.thermalize_network(y0, target, 0., network_params)
        t1 = time.time()
        
        nudge_equi = nn.thermalize_network(free_equi, target, self.beta, network_params)
        
        dEdParams_free = nn.params_derivative(self.get_tuple_terms(free_equi, 0), network_params)
        dEdParams_nudge = nn.params_derivative(self.get_tuple_terms(nudge_equi, 0), network_params)
        #dEdParams_free = nn.params_derivative(free_equi[0,:], network_params)
        #dEdParams_nudge = nn.params_derivative(nudge_equi[0,:], network_params)

        for k in range(1, N_data):
            dEdParams_free = jax.tree_map(jnp.add, dEdParams_free, nn.params_derivative(self.get_tuple_terms(free_equi, k), network_params))
            dEdParams_nudge = jax.tree_map(jnp.add, dEdParams_nudge, nn.params_derivative(self.get_tuple_terms(nudge_equi, k), network_params))
        
        mean_func = lambda x: jnp.divide(x, N_data)
        mean_dEdParams_free = jax.tree_map(mean_func, dEdParams_free)
        mean_dEdParams_nudge = jax.tree_map(mean_func, dEdParams_nudge)
        
        gradient = jax.tree_map(jnp.subtract, mean_dEdParams_nudge, mean_dEdParams_free)
        
        cost = jax.vmap(nn.distance_function, (0, 0, None))(free_equi, target, network_params)
        del free_equi, nudge_equi
        
        return jnp.mean(cost), jax.tree_map(self.devided_by_beta, gradient)

    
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
    
    def vtrain(self, N_epoch, learning_rate, input_data, target, show_process = False, dynamical_save = False, suffix = ""):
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
            
            #paramsL.append(running_params)
            #costL.append(cost)
            
            #jnp.savez(dir_cost + "/cost_{0}.npy".format(k), cost)
            #jnp.savez(dir_params + "/params_{0}.npz".format(k), running_params)
            save_list(dir_cost + "/cost_{0}".format(k), cost)
            save_list(dir_params + "/params_{0}".format(k), running_params)
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return 0
    

class BigDataMGD(train.moment_gradient_descent):
    def create_folder(self, nf):
        if os.path.exists(nf) and os.path.isdir(nf):
            shutil.rmtree(nf)
        os.mkdir(nf)
    
    def vtrain(self, N_epoch, learning_rate, input_data, target, r=0.9, show_process = False, dynamical_save = False, suffix = "", directory="./"):
        running_params = self.network_params_0
        #paramsL = [running_params]
        costL = []
        print(self.nn)
        dir_cost, dir_params = "costL_"+ suffix, "paramsL_"+ suffix
        
        #self.create_folder(directory + dir_cost)
        self.create_folder(directory + '/' + dir_params)
        def zero_func(x): return 0. * x
        
        last_grad = jax.tree_map(zero_func, running_params)
        
        for k in range(0, N_epoch):
            #grad_args = input_data, target, self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init
            t0 = time.time()
            cost, params_g = jax.vmap(self.grad_method.grad_func, (None,None,None,0,None,None))(input_data, target, self.nn, running_params, self.grad_method.batch_size, self.grad_method.M_init)
            t1 = time.time()
            last_grad, running_params = jax.vmap(self.optimize_step, (0,0,None,0,None))(running_params, params_g, learning_rate, last_grad, r)
            t2 = time.time()
            
            #paramsL.append(running_params)
            costL.append(cost)
            
            #save_list(dir_cost + "/cost_{0}".format(k), cost)
            if (k+1)%500==0 or k==0: 
                save_list(directory + "/" + dir_params + "/params_{0}".format(k), running_params)
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return dir_cost, costL
    
    
