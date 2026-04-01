#!/usr/bin/env python
# coding: utf-8

# In[2]:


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


# In[3]:


current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)


# In[4]:


import funcs
from funcs import save_list


# In[43]:


from functools import partial

class Force_Perturb_Lattice(funcs.Perturb_Output_Lattice):
    def external_force(self, y, target, params):
        F = 0. * y
        yt = y[self.ind_fixed[:,0], self.ind_fixed[:,1]]-target
        return F.at[self.ind_fixed[:,0], self.ind_fixed[:,1]].set(-jnp.sin(yt))
    
    def total_force(self, t, y, target, params, dy=0.):
        F0 = -jax.grad(self.nn.internal_energy, argnums=0)(y, params)
        F1 = self.external_force(y, target, params)
        return F0 + dy * F1
    
    def single_run_func(self, y0, target, params, dy=0.):
        # Find equilibrium for single piece of data
        
        t_span = [0, self.runtime]
        
        odefunc = lambda t, y, args: self.total_force(t, y, target, params, dy)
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
    def thermalize_network_ode(self, y0, target, params, dy=0.):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0,target: self.single_run_func(y0, target, params, dy)
        y = jax.vmap(run_func, (0,0))(y0,target)
        return y
    
    def total_force_opt(self, y, target, params, dy=0.):
        return -self.total_force(0., y, target, params, dy)
    
    #@partial(jax.jit, static_argnames=['self'])
    def single_run_func_opt(self, y0, target, params, dy=0.):
        # This use Optax to find the equilibrium
        opt_state = self.optimizer.init(y0)
        tries = 0
        absF = 1.
        y = y0
        
        @jax.jit
        def update_func(y, opt_state):
            F = self.total_force_opt(y, target, params, dy)
            updates, opt_state = self.optimizer.update(F, opt_state)
            y = optax.apply_updates(y, updates)
            return y, opt_state, F
        
        def cond_func(vals):
            absF, tries, y, opt_state = vals
            return jnp.logical_and(absF>self.tol, tries<self.maxtime)
        
        def body_func(vals):
            absF, tries, y, opt_state = vals
            y, opt_state, F = update_func(y, opt_state)
            absF = jnp.sum(jnp.asarray((jax.tree_util.tree_leaves(jax.tree.map(jnp.linalg.norm, F)))))
            tries += 1
            return absF, tries, y, opt_state
        
        init_vals = absF, tries, y, opt_state
        absF, tries, y, opt_state = jax.lax.while_loop(cond_func, body_func, init_vals)
            
        return y
    
    @partial(jax.jit, static_argnames=['self'])
    def thermalize_network_opt(self, y0, target, params, dy=0.):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0, target: self.single_run_func_opt(y0, target, params, dy)
        y = jax.vmap(run_func, (0,0))(y0,target)
        return y
    
    #@partial(jax.jit, static_argnames=['self'])
    def __call__(self, N_fold, params, seeds):
        target_x = jnp.zeros(N_fold, dtype=jnp.float32)
        target_y = jnp.ones(N_fold, dtype=jnp.float32) * jnp.pi/2
        y0 = self.get_initial_state(N_fold, seeds)
        y_equi = self.thermalize_network_opt(y0, target_x, params)
        py_x = self.thermalize_network_opt(y_equi, target_x, params, self.dy)
        py_y = self.thermalize_network_opt(y_equi, target_y, params, self.dy)
        
        return y0, y_equi, py_x, py_y


# In[44]:


def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [51,51]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,1],[2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)

optimizer = optax.adamax(0.001)
opt_params = opt_params=(1e-6, 500000)

lattice_structure = N, input_index, output_index, lattice_shape

nn_name = "NNSQ1"
size = "{0}x{1}".format(*lattice_shape)

nn = funcs.Tangent_NN_SQL(lattice_structure, coup_func, bias_func, cost_func)
#nn = funcs.Tangent_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
params = nn.get_initial_params(100)

p_out = Force_Perturb_Lattice(nn, ind_fixed=jnp.asarray([[25,25]]), dy=0.000001, optimizer=optimizer, opt_params=opt_params)


# In[49]:


N_case = 250
seeds = np.random.randint(0, 10000000, N_case)
print("seeds for params are:", seeds)
nn_paramsL = [funcs.init_func(nn, seed) for seed in seeds]
#nn_paramsL = jax.vmap(funcs.init_func, (None,0))(nn, seeds)

p_seeds = np.random.randint(0, 10000000, N_case)
N_fold = 1000
print("seeds for initial states are:", p_seeds)

y1L = []
py_xL = []
py_yL = []

for k in range(N_case):
    t0 = time.time()
    y0, y1, py_x, py_y = p_out(N_fold, nn_paramsL[k], p_seeds[k])
    y1L.append(y1)
    py_xL.append(py_x)
    py_yL.append(py_y)
    t1 = time.time()
    print(k, t1-t0)
    
cy1_out = np.concatenate(y1L)
cyx_out = np.concatenate(py_xL)
cyy_out = np.concatenate(py_yL)
print("max deviation is:", np.max(np.abs(np.sin(cy1_out-cyx_out))))
print("max deviation is:", np.max(np.abs(np.sin(cy1_out-cyy_out))))


# In[48]:


save_list("cye_out_"+nn_name+size, cy1_out)
save_list("cyx_out_"+nn_name+size, cyx_out)
save_list("cyy_out_"+nn_name+size, cyy_out)

save_list("nparamsL_"+nn_name+size, nn_paramsL)


# In[ ]:




