#!/usr/bin/env python
# coding: utf-8

# In[1]:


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

print(jax.devices())


# In[2]:


current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)


# In[3]:


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[4]:


import jax.numpy as jnp
from functools import partial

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


# In[5]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def train_func(nn:fm.Network, params_0, grad_method, trainer=train.gradient_descent):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def optax_train_func(nn:fm.Network, params_0, grad_method):
    train_task = train.optax_optimize(grad_method, nn, params_0, optimizer=optax.adam)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL


# In[6]:


def extract_params(NN_params):
    # this extract params for simple square lattice from paremeters of a NNSQ
    return (NN_params[0][0], NN_params[0][1]), NN_params[1]

def scan_for_equi(input_data, seeds, params, nn:fm.Network):
    # This function find different equilibrium
    def run_network(seed):
        y0 = nn.get_initial_state(input_data, seed)
        y = nn.thermalize_network(y0, target, 0., params)
        return y
    
    y = jax.vmap(run_network, (0))(seeds)
    axes = np.arange(0, len(jnp.shape(y)))
    axes[0] = 1
    axes[1] = 0
    return jnp.transpose(y, axes=axes)


# # Calculate different correlation function
# 
# In the following, if not specified, $\langle * \rangle = \langle * \rangle_{SFP}$ refers to average over stable fixed points. This average is attained by initialize and run the system for multiple times.
# 
# ## Input sensitivity
# 
# With this correlatioin we see how the network response to the deviation of the input.
# 
# $$
# \begin{split}
# \Gamma_{in}(i) = \frac{\langle \Delta S_i \cdot \Delta S_{in} \rangle}{\sqrt{\langle \Delta S_i \rangle^2 \langle \Delta S_{in} \rangle^2 }} = \frac{\langle \Delta \phi_i \cos(\phi_i - \phi_{in}) \Delta \phi_{in} \rangle}{\sqrt{\langle \Delta \phi_i \rangle^2 \langle \Delta \phi_{in} \rangle^2 }} 
# \end{split}
# $$
# 
# ## Output Linear Response
# 
# With this we know how different nodes response to the force at the output node.
# 
# $$
# \begin{split}
# \Lambda_{out}(i) = \frac{\langle \Delta S_i \cdot F_{out} \rangle}{\sqrt{\langle \Delta S_i \rangle^2 \langle F_{out} \rangle^2 }} = \frac{\langle \Delta \phi_i \cos(\phi_i - \phi_{out}) F_{out} \rangle}{\sqrt{\langle \Delta \phi_i \rangle^2 \langle F_{out} \rangle^2 }} 
# \end{split}
# $$
# 
# ## Connection Response
# 
# With this we know the correlation of weight gradients to the cost funciton. 
# 
# $$
# \Pi_{ij} = \frac{\langle \cos(\phi_i - \phi_j) C \rangle - \langle \cos(\phi_i - \phi_j) \rangle \langle C \rangle}{\sqrt{\langle \cos(\phi_i - \phi_j) \rangle^2 \langle C \rangle^2}}
# $$

# In[7]:


# Introduce disturbance into the system
# Disturb (some) of the input nodes, others unchanged
from functools import partial

class Perturb_Input_Lattice:
    def __init__(self, nn:fm.Network, ind_fixed=[], dy = 0, run_params=(1000, 1e-6, 1e-3), opt_params=(1e-6, 100000), optimizer = None):
        self.runtime, self.atol, self.rtol = run_params
        self.nn = nn
        self.input_mask = jnp.ones(nn.input_mask.shape)
        #print(self.input_mask.shape)
        self.ind_fixed = ind_fixed
        self.input_mask = self.input_mask.at[ind_fixed[:,0], ind_fixed[:,1]].set(0.)
        self.dy = dy
    
        self.tol, self.maxtime = opt_params
        self.optimizer = optimizer
        if optimizer==None:
            self.thermalize_network_opt = self.thermalize_network_ode
        
    def get_initial_state(self, N_data, seed):
        rng = jax.random.key(seed)
        data_key, init_key = jax.random.split(rng)
        fixed_value = jax.random.uniform(data_key, shape=(N_data, self.ind_fixed.shape[0]), minval=-jnp.pi, maxval=jnp.pi)

        y0 = jax.random.uniform(init_key, shape=(N_data, *self.nn.network_structure[3]), minval=-jnp.pi, maxval=jnp.pi)
        #y0 = y0.at[:,input_index[:,0], input_index[:,1]].set(fixed_value)
        return y0
           
    def total_force(self, t, y, params):
        return -jax.grad(self.nn.internal_energy, argnums=0)(y, params) * self.input_mask
    
    def single_run_func(self, y0, params):
        # Find equilibrium for single piece of data
        
        t_span = [0, self.runtime]
        
        odefunc = lambda t, y, args: self.total_force(t, y, params)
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
    def thermalize_network_ode(self, y0, params):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0: self.single_run_func(y0, params)
        y = jax.vmap(run_func, (0))(y0)
        return y
    
    #===============Search equilibriums with optimization===============
    
    def total_force_opt(self, y, params):
        return -self.total_force(0., y, params)
    
    #@partial(jax.jit, static_argnames=['self'])
    def single_run_func_opt(self, y0, params):
        # This use Optax to find the equilibrium
        opt_state = self.optimizer.init(y0)
        tries = 0
        absF = 1.
        y = y0
        
        @jax.jit
        def update_func(y, opt_state):
            F = self.total_force_opt(y, params)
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
    def thermalize_network_opt(self, y0, params):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0: self.single_run_func_opt(y0, params)
        y = jax.vmap(run_func, (0))(y0)
        return y
    
    #@partial(jax.jit, static_argnames=['self'])
    def __call__(self, N_fold, params, seeds):
        y0 = self.get_initial_state(N_fold, seeds)
        y_equi = self.thermalize_network_opt(y0, params)
        y1 = y_equi.at[:, self.ind_fixed[:,0], self.ind_fixed[:,1]].add(self.dy)
        y_perturb = self.thermalize_network_opt(y1, params)
        
        return y0, y_equi, y_perturb
    
class Perturb_Output_Lattice(Perturb_Input_Lattice):
    def total_force(self, t, y, params, dy=0.):
        F = -jax.grad(self.nn.internal_energy, argnums=0)(y, params)
        return F.at[self.ind_fixed[:,0], self.ind_fixed[:,1]].add(dy)
    
    def single_run_func(self, y0, params, dy=0.):
        # Find equilibrium for single piece of data
        
        t_span = [0, self.runtime]
        
        odefunc = lambda t, y, args: self.total_force(t, y, params, dy)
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
    def thermalize_network_ode(self, y0, params, dy=0.):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0: self.single_run_func(y0, params, dy)
        y = jax.vmap(run_func, (0))(y0)
        return y
    
    def total_force_opt(self, y, params, dy=0.):
        return -self.total_force(0., y, params, dy)
    
    #@partial(jax.jit, static_argnames=['self'])
    def single_run_func_opt(self, y0, params, dy=0.):
        # This use Optax to find the equilibrium
        opt_state = self.optimizer.init(y0)
        tries = 0
        absF = 1.
        y = y0
        
        @jax.jit
        def update_func(y, opt_state):
            F = self.total_force_opt(y, params, dy)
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
    def thermalize_network_opt(self, y0, params, dy=0.):
        # Tree_map single_run_func with multiple data and target
        run_func = lambda y0: self.single_run_func_opt(y0, params, dy)
        y = jax.vmap(run_func, (0))(y0)
        return y
    
    #@partial(jax.jit, static_argnames=['self'])
    def __call__(self, N_fold, params, seeds):
        y0 = self.get_initial_state(N_fold, seeds)
        y_equi = self.thermalize_network_opt(y0, params)
        y_perturb = self.thermalize_network_opt(y_equi, params, self.dy)
        
        return y0, y_equi, y_perturb
    


# In[8]:


def Input_Sensitivity(pn:Perturb_Input_Lattice, y1, y2):
    def single_IS_func(pn, y1, y2):
        ind = pn.ind_fixed[0]
        y_in = y1[ind[0], ind[1]]
        #print(y_in)
        dy = y2-y1
        return dy*jnp.cos(y1-y_in), jnp.abs(dy)
    
    upper, lower = jax.vmap(single_IS_func, (None, 0, 0))(pn, y1, y2)
    return (1e-12+ upper.mean(axis=0))/(1e-12+lower.mean(axis=0))

def Output_Sensitivity(pn:Perturb_Output_Lattice, y1, y2):
    return Input_Sensitivity(pn, y1, y2)

    


# In[56]:


def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [100,100]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,1],[2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)

# Set the temperature
T = 1e-3

optimizer = optax.adamax(0.001)
opt_params = opt_params=(1e-6, 400000)

lattice_structure = N, input_index, output_index, lattice_shape

nn_name = "NNSQ1"
size = "{0}x{1}".format(*lattice_shape)

print("Task:", size, nn_name)

nn = Tangent_NN_SQL(lattice_structure, coup_func, bias_func, cost_func)
#nn = Tangent_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func)
params_0 = nn.get_initial_params(100)


# In[57]:


p_in = Perturb_Input_Lattice(nn, ind_fixed=jnp.asarray([[50,50]]), dy=0.00001, optimizer=optimizer, opt_params=opt_params)
p_out = Perturb_Output_Lattice(nn, ind_fixed=jnp.asarray([[50,50]]), dy=0.00001, optimizer=optimizer, opt_params=opt_params)


print("opt params: tol={0}, maxtime={1}".format(*opt_params))


N_case = 100
seeds = np.random.randint(0, 10000000, N_case)
print("seeds for params are:", seeds)
nn_paramsL = [init_func(nn, seed) for seed in seeds]


# In[59]:


p_seeds = np.random.randint(0, 10000000, N_case)
N_fold = 1000
print("seeds for initial states are:", p_seeds)
t0 = time.time()
yls_in = [p_in(N_fold, nn_paramsL[k], p_seeds[k]) for k in range(N_case)]
yls_out = [p_out(N_fold, nn_paramsL[k], p_seeds[k]) for k in range(N_case)]
t1 = time.time()
print(t1-t0)


# In[60]:


ll_in = list(zip(*yls_in))
ll_out = list(zip(*yls_out))


# In[61]:


cy1_in = np.concatenate(ll_in[1])
cy2_in = np.concatenate(ll_in[2])

cy1_out = np.concatenate(ll_out[1])
cy2_out = np.concatenate(ll_out[2])
print(np.max(np.abs(np.sin(cy1_in-cy2_in))))
print(np.max(np.abs(np.sin(cy1_out-cy2_out))))

print(np.sum(np.abs(np.sin(cy1_in-cy2_in))>0.01))
print(np.sum(np.abs(np.sin(cy1_out-cy2_out))>0.01))


# In[62]:




save_list("cy1_in_"+nn_name+size, cy1_in)
save_list("cy1_out_"+nn_name+size, cy1_out)
save_list("cy2_in_"+nn_name+size, cy2_in)
save_list("cy2_out_"+nn_name+size, cy2_out)

save_list("paramsL_"+nn_name+size, nn_paramsL)

