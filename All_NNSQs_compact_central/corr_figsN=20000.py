#!/usr/bin/env python
# coding: utf-8

# In[61]:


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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print(jax.devices())


# In[62]:


current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

import lattices
import BD_Train as bdt
import networks


# In[63]:


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

load_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/All_NNSQs_compact_central/"
def load_params(ind, suffix):
    if ind<1001:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_0-999")
        params = paramsL[ind]
    else:
        paramsL = load_data(load_dir+"paramsL_"+suffix+"/params_{0}-{1}".format((ind//1000)*1000, (ind//1000)*1000+999))
        params = paramsL[ind%1000-1]
    del paramsL
    return params


# In[64]:


input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)


# In[65]:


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

def extract_vtree(ind, vtree):
    output = []
    for term in vtree:
        if isinstance(term, jnp.ndarray) or isinstance(term, np.ndarray):
            output.append(term[ind,...])
        else:
            output.append(extract_vtree(ind, term))
    return tuple(output)


# In[66]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))
lattice_shape = [15,15]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[6,6],[7,10]], dtype=jnp.int32)
output_index = jnp.asarray([[10,8]], dtype=jnp.int32)

# Set the temperature
T = 1e-3

opt_params=(1e-6, 50000)

optimizer = optax.adamax(0.001)

lattice_structure = N, input_index, output_index, lattice_shape
cor_sq = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, opt_params=opt_params, optimizer=optimizer)
cor_3nsq = lattices.NNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, opt_params=opt_params, optimizer=optimizer)
cor_p3nsq = lattices.P3N_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, opt_params=opt_params, optimizer=optimizer)
cor_4nsq = lattices.NNNN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, opt_params=opt_params, optimizer=optimizer)


# In[67]:


costL_4nsq = load_data("costL_4NSQ")
costL_p3nsq = load_data("costL_P3NSQ")
costL_3nsq = load_data("costL_3NSQ")
costL_sq = load_data("costL_SQ")


# In[68]:


# In[69]:


from functools import partial
class Perturb_Lattice:
    def __init__(self, nn:fm.Network, ind_fixed=[], ind_per=[], dy = 0, run_params=(1000, 1e-6, 1e-3), opt_params=(1e-6, 50000), optimizer = None):
        self.runtime, self.atol, self.rtol = run_params
        self.nn = nn
        self.input_mask = jnp.ones(nn.input_mask.shape)
        #print(self.input_mask.shape)
        self.ind_fixed = ind_fixed
        self.ind_per = ind_per
        self.input_mask = self.input_mask.at[ind_fixed[:,0], ind_fixed[:,1]].set(0.)
        self.dy = dy
    
        self.tol, self.maxtime = opt_params
        self.optimizer = optimizer
        if optimizer==None:
            self.thermalize_network_opt = self.thermalize_network_ode
        

    def get_initial_state(self, N_fold, seed, fixed_data=jnp.asarray([])):
        rng = jax.random.PRNGKey(seed)
        data_seeds = jax.random.randint(rng, shape=(N_fold,), minval=0, maxval=1000000000)
        
        if fixed_data.shape[0]>0:
            N_data = fixed_data.shape[0]
            y0 = jax.random.uniform(rng, shape=(N_fold, N_data, *self.nn.network_structure[3]), minval=-jnp.pi, maxval=jnp.pi)
            y0 = y0.at[:, :, self.nn.network_structure[1][:,0], self.nn.network_structure[1][:,1]].set(fixed_data)
            return jnp.concatenate(y0)
        else:
            y0 = jax.random.uniform(rng, shape=(N_fold, *self.nn.network_structure[3]), minval=-jnp.pi, maxval=jnp.pi)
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
    
    @staticmethod
    def tree_expand(tree, n):
        def leaf_expand(leaf):
            return jnp.tensordot(jnp.ones(n), leaf, 0)
        return jax.tree.map(leaf_expand, tree)

    @staticmethod
    def pad_data(y, N_devices):
        
        def pad_func(y):
            N_data = y.shape[0]
            N_per = N_data//N_devices
            y_pad = jnp.pad(y, ((0, N_devices-N_data%N_devices),(0,0)), mode='constant')
            return y_pad

        def reshape_func(y):
            N_data = y.shape[0]
            N_rem  = N_data%N_devices
            N_per = N_data//N_devices
            return y.reshape(N_devices, N_per+int(N_rem==1), *y.shape[1:])
        
        N_data = target.shape[0]
        if N_data%N_devices==0:
            return jax.tree.map(reshape_func, y)
        else:
            y_pad = jax.tree.map(pad_func, y)
            return jax.tree.map(reshape_func, y_pad)


    @partial(jax.jit, static_argnames=['self'])
    def pmap_thermalize_ode(self, y0, params):
        devices = jax.devices()
        N_devices = len(devices)
        N_data = y0.shape[0]
        N_rem = N_data % N_devices

        y0_run = self.pad_data(y0, N_devices)

        params_run = self.tree_expand(params, N_devices)
        beta_run = self.tree_expand(beta, N_devices)

        #print(y0_run.shape, params[0].shape)
        y_run = jnp.concatenate(jax.pmap(self.thermalize_network_ode)(y0_run, params_run))
        return y_run[0:N_data,...]
    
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
    
    @partial(jax.jit, static_argnames=['self'])
    def pmap_thermalize_opt(self, y0,  params):
        devices = jax.devices()
        N_devices = len(devices)
        N_data = y0.shape[0]
        N_rem = N_data % N_devices

        y0_run = self.pad_data(y0, N_devices)

        params_run = self.tree_expand(params, N_devices)
        beta_run = self.tree_expand(beta, N_devices)

        #print(y0_run.shape, params[0].shape)
        y_run = jnp.concatenate(jax.pmap(self.thermalize_network_opt)(y0_run, params_run))
        return y_run[0:N_data,...]
    
    #@partial(jax.jit, static_argnames=['self'])
    def __call__(self, N_fold, params, seeds, fixed_data=jnp.asarray([[]])):
        y0 = self.get_initial_state(N_fold, seeds, fixed_data)
        target = jnp.zeros([y0.shape[0], self.nn.network_structure[2].shape[0]])
        #y_equi = self.nn.thermalize_network(y0, target, 0., params)
        y_equi = self.thermalize_network_opt(y0, params)
        y1 = y_equi.at[:, self.ind_per[:,0], self.ind_per[:,1]].add(self.dy)
        y_perturb = self.thermalize_network_opt(y1, params)
        #y_perturb = self.pmap_thermalize_opt(y1, params)
        
        return y0, y_equi, y_perturb
    
def extract_term(tree, ind):
    output = []
    for term in tree:
        if isinstance(term, jnp.ndarray) or isinstance(term, np.ndarray):
            output.append(term[ind])
        else:
            output.append(extract_term(term, ind))
    return tuple(output)

def perturb_func(nn, N_fold, seeds, ind_fixed, ind_per, v_params, dy=1e-5, opt_params=(1e-6, 50000), optimizer=optimizer):
    p_func = Perturb_Lattice(nn, ind_fixed=ind_fixed, ind_per=ind_per, dy=dy, opt_params=opt_params, optimizer=optimizer)
    func = lambda params, seeds: p_func(N_fold, params, seeds, input_data)
    _, y1, y2 = jax.vmap(func, (0,0))(v_params, seeds)
    return y1, y2

def perturb_network(nn, N_fold, seeds, v_params, dy=1e-5, opt_params=(1e-6, 50000), optimizer=optimizer):
    ind_fixed = jnp.asarray([[6,6], [7,10], [10,8]])
    y1_out, y2_out = perturb_func(nn, N_fold, seeds, jnp.asarray([[10,8]]), jnp.asarray([[10,8]]), v_params)
    y1_in1, y2_in1 = perturb_func(nn, N_fold, seeds, jnp.asarray([[6,6]]), jnp.asarray([[6,6]]), v_params)
    y1_in2, y2_in2 = perturb_func(nn, N_fold, seeds, jnp.asarray([[7,10]]), jnp.asarray([[7,10]]), v_params)
    return (y1_out, y2_out), (y1_in1, y2_in1), (y1_in2, y2_in2)

class Spin_Correlation:
    def __init__(self, ind, shape):
        self.ind = ind
        self.shape = shape
        
    def diff_y(self, S):
        # This calculate the difference of y and its average
        # y is supoposed to be multiple set of data
        # The input is spins, with structure [2,m,N,M]
        return S - self.tile_S(S.mean(axis=1), S.shape[1])
    
    def tile_S(self, S, mul):
        return jax.vmap(jnp.tile, (0, None))(S, [mul,1,1])
    
    def single_node_mean(self, S):
        S0 = S[:,:,self.ind[0], self.ind[1]]
        return jnp.sum(jnp.transpose(jax.vmap(jax.vmap(jnp.multiply, (None, -1)), (None,-1))(S0, S), [2,3,1,0]), axis=0)
    
    def __call__(self, y):
        S = jnp.asarray([jnp.cos(y), jnp.sin(y)])
        # Calsulate fluctuations: dS - <dS>
        S_fluc = self.diff_y(S)
        #print(S_fluc)
        corr = self.single_node_mean(S_fluc).mean(axis=0)
        var_S0 = jnp.mean(jnp.sum(jnp.square(S_fluc[:,:,self.ind[0], self.ind[1]]), axis=0), axis=0)
        var_S = jnp.mean(jnp.sum(jnp.square(S_fluc), axis=0), axis=0)
        return corr #/jnp.sqrt(1e-12 + var_S * var_S0)

class Differential_Spin_Response:
    def __init__(self, ind, shape):
        self.ind = ind
        self.shape = shape
        
    def diff_y(self, S):
        # This calculate the difference of y and its average
        # y is supoposed to be multiple set of data
        # The input is spins, with structure [2,m,N,M]
        return S - self.tile_S(S.mean(axis=1), S.shape[1])
    
    def tile_S(self, S, mul):
        return jax.vmap(jnp.tile, (0, None))(S, [mul,1,1])
    
    def single_node_mean(self, S):
        S0 = S[:,:,self.ind[0], self.ind[1]]
        return jnp.sum(jnp.transpose(jax.vmap(jax.vmap(jnp.multiply, (None, -1)), (None,-1))(S0, S), [2,3,1,0]), axis=0)
    
    def __call__(self, y1, y2):
        S1 = jnp.asarray([jnp.cos(y1), jnp.sin(y1)])
        S2 = jnp.asarray([jnp.cos(y2), jnp.sin(y2)])
        dS = (S2 - S1)/1e-5
        #print(jnp.max(dS))
        # Calsulate fluctuations: dS - <dS>
        S_fluc = self.diff_y(dS)
        corr = self.single_node_mean(S_fluc).mean(axis=0)
        var_S0 = jnp.mean(jnp.sum(jnp.square(S_fluc[:,:,self.ind[0], self.ind[1]]), axis=0), axis=0)
        var_S = jnp.mean(jnp.sum(jnp.square(S_fluc), axis=0), axis=0)
        return corr #/ jnp.sqrt(1e-40 + var_S * var_S0)

def disorder_ave(func, args, vaxes):
    vy = jax.vmap(func, vaxes)(*args)
    return jnp.mean(jnp.square(vy), axis=0)


# In[70]:


# Load parameters with specific index
param_ind = 20000-1
v_params_sq = load_params(param_ind, "SQ")
v_params_3nsq = load_params(param_ind, "3NSQ")
v_params_p3nsq = load_params(param_ind, "P3NSQ")
v_params_4nsq = load_params(param_ind, "4NSQ")


# In[ ]:


N_fold = 100
N_case = 100
seeds = jnp.arange(0, N_case)
seeds = jnp.asarray(np.random.randint(0, 1000000, N_case))
print(seeds)
ind_per = jnp.asarray([[5,3]])
#y1_out, y2_out = perturb_func(cor_sq, N_fold, seeds, ind_fixed, ind_per, v_params_sq)
t0 = time.time()
ysq_out, ysq_in1, ysq_in2 = perturb_network(cor_sq, N_fold, seeds, v_params_sq)
t1 = time.time()
print(t1-t0)

y3nsq_out, y3nsq_in1, y3nsq_in2 = perturb_network(cor_3nsq, N_fold, seeds, v_params_3nsq)
t2 = time.time()
print(t2-t1)

yp3nsq_out, yp3nsq_in1, yp3nsq_in2 = perturb_network(cor_p3nsq, N_fold, seeds, v_params_p3nsq)
t3 = time.time()
print(t3-t2)

y4nsq_out, y4nsq_in1, y4nsq_in2 = perturb_network(cor_4nsq, N_fold, seeds, v_params_4nsq)
t4 = time.time()
print(t4-t3)


# In[ ]:


dy = y4nsq_out[0] - y4nsq_out[1]
jnp.max(jnp.abs(jnp.sin(dy)))


# In[ ]:


ind_in1 = [6,6]
ind_in2 = [7,10]
ind_out = [10,8]
shape = [15,15]
SC_func1 = Spin_Correlation(ind_in1, shape)
SC_func2 = Spin_Correlation(ind_in2, shape)
SC_func3 = Spin_Correlation(ind_out, shape)


# In[ ]:


SC_sq_in1 = disorder_ave(SC_func1, [ysq_in1[0]], (0))
SC_sq_in2 = disorder_ave(SC_func2, [ysq_in2[0]], (0))
SC_sq_out = disorder_ave(SC_func3, [ysq_out[0]], (0))
sum_SC_sq = SC_sq_out + SC_sq_in1 + SC_sq_in2

SC_3nsq_in1 = disorder_ave(SC_func1, [y3nsq_in1[0]], (0))
SC_3nsq_in2 = disorder_ave(SC_func2, [y3nsq_in2[0]], (0))
SC_3nsq_out = disorder_ave(SC_func3, [y3nsq_out[0]], (0))
sum_SC_3nsq = SC_3nsq_out + SC_3nsq_in1 + SC_3nsq_in2

SC_p3nsq_in1 = disorder_ave(SC_func1, [yp3nsq_in1[0]], (0))
SC_p3nsq_in2 = disorder_ave(SC_func2, [yp3nsq_in2[0]], (0))
SC_p3nsq_out = disorder_ave(SC_func3, [yp3nsq_out[0]], (0))
sum_SC_p3nsq = SC_p3nsq_out + SC_p3nsq_in1 + SC_p3nsq_in2

SC_4nsq_in1 = disorder_ave(SC_func1, [y4nsq_in1[0]], (0))
SC_4nsq_in2 = disorder_ave(SC_func2, [y4nsq_in2[0]], (0))
SC_4nsq_out = disorder_ave(SC_func3, [y4nsq_out[0]], (0))
sum_SC_4nsq = SC_4nsq_out + SC_4nsq_in1 + SC_4nsq_in2


# In[ ]:


fig, ax = plt.subplots(4,4, figsize=(10,10))
ax[0,0].imshow(SC_sq_out, vmin=0, vmax=1)
ax[0,1].imshow(SC_sq_in1, vmin=0, vmax=1)
ax[0,2].imshow(SC_sq_in1, vmin=0, vmax=1)
ax[0,3].imshow(sum_SC_sq, vmin=0, vmax=1)

ax[1,0].imshow(SC_3nsq_out, vmin=0, vmax=1)
ax[1,1].imshow(SC_3nsq_in1, vmin=0, vmax=1)
ax[1,2].imshow(SC_3nsq_in1, vmin=0, vmax=1)
ax[1,3].imshow(sum_SC_3nsq, vmin=0, vmax=1)

ax[2,0].imshow(SC_p3nsq_out, vmin=0, vmax=1)
ax[2,1].imshow(SC_p3nsq_in1, vmin=0, vmax=1)
ax[2,2].imshow(SC_p3nsq_in1, vmin=0, vmax=1)
ax[2,3].imshow(sum_SC_p3nsq, vmin=0, vmax=1)

ax[3,0].imshow(SC_4nsq_out, vmin=0, vmax=1)
ax[3,1].imshow(SC_4nsq_in1, vmin=0, vmax=1)
ax[3,2].imshow(SC_4nsq_in1, vmin=0, vmax=1)
ax[3,3].imshow(sum_SC_4nsq, vmin=0, vmax=1)

fig.tight_layout()
fig.savefig("UN_Spin_Correlation_N={0}.pdf".format(param_ind), dpi=150)
fig.savefig("UN_Spin_Correlation_N={0}.png".format(param_ind), dpi=150)


# In[ ]:


jnp.max(SC_4nsq_in1)


# In[ ]:


SR_func0 = Differential_Spin_Response(ind_out, shape)
SR_func1 = Differential_Spin_Response(ind_in1, shape)
SR_func2 = Differential_Spin_Response(ind_in2, shape)

def transpose_ys(y1, y2):
    def tfunc(y):
        sy = y.reshape(100,N_fold,4, *y.shape[2:])
        sy = jnp.transpose(sy, axes=[0,2,1,3,4])
        return jnp.concatenate(sy, axis=0)
    return tfunc(y1), tfunc(y2)


# In[ ]:


SR_sq_in1 = disorder_ave(SR_func1, ysq_in1, (0))
SR_sq_in2 = disorder_ave(SR_func2, ysq_in2, (0))
SR_sq_out = disorder_ave(SR_func0, ysq_out, (0))
sum_SR_sq = SR_sq_in1 + SR_sq_in2 + SR_sq_out

SR_3nsq_in1 = disorder_ave(SR_func1, y3nsq_in1, (0))
SR_3nsq_in2 = disorder_ave(SR_func2, y3nsq_in2, (0))
SR_3nsq_out = disorder_ave(SR_func0, y3nsq_out, (0))
sum_SR_3nsq = SR_3nsq_in1 + SR_3nsq_in2 + SR_3nsq_out

SR_p3nsq_in1 = disorder_ave(SR_func1, yp3nsq_in1, (0))
SR_p3nsq_in2 = disorder_ave(SR_func2, yp3nsq_in2, (0))
SR_p3nsq_out = disorder_ave(SR_func0, yp3nsq_out, (0))
sum_SR_p3nsq = SR_p3nsq_in1 + SR_p3nsq_in2 + SR_p3nsq_out

SR_4nsq_in1 = disorder_ave(SR_func1, y4nsq_in1, (0))
SR_4nsq_in2 = disorder_ave(SR_func2, y4nsq_in2, (0))
SR_4nsq_out = disorder_ave(SR_func0, y4nsq_out, (0))
sum_SR_4nsq = SR_4nsq_in1 + SR_4nsq_in2 + SR_4nsq_out


'''
SR_sq_in1 = disorder_ave(SR_func1, transpose_ys(*y4nsq_in1), (0))
SR_sq_in2 = disorder_ave(SR_func2, transpose_ys(*y4nsq_in2), (0))
SR_sq_out = disorder_ave(SR_func0, transpose_ys(*y4nsq_out), (0))
'''


# In[ ]:


dy = y4nsq_out[0] - y4nsq_out[1]
jnp.max(jnp.abs(jnp.sin(dy)))


# In[ ]:


jnp.max(SR_4nsq_in1)


# In[ ]:


fig, ax = plt.subplots(4,4, figsize=(10,10))

vmax = 1
ax[0,0].imshow(SR_sq_in1, vmin=0, vmax=vmax)
ax[0,1].imshow(SR_sq_in2, vmin=0, vmax=vmax)
ax[0,2].imshow(SR_sq_out, vmin=0, vmax=vmax)
ax[0,3].imshow(sum_SR_sq, vmin=0, vmax=vmax)

ax[1,0].imshow(SR_3nsq_in1, vmin=0, vmax=vmax)
ax[1,1].imshow(SR_3nsq_in2, vmin=0, vmax=vmax)
ax[1,2].imshow(SR_3nsq_out, vmin=0, vmax=vmax)
ax[1,3].imshow(sum_SR_3nsq, vmin=0, vmax=vmax)

ax[2,0].imshow(SR_p3nsq_in1, vmin=0, vmax=vmax)
ax[2,1].imshow(SR_p3nsq_in2, vmin=0, vmax=vmax)
ax[2,2].imshow(SR_p3nsq_out, vmin=0, vmax=vmax)
ax[2,3].imshow(sum_SR_p3nsq, vmin=0, vmax=vmax)

ax[3,0].imshow(SR_4nsq_in1, vmin=0, vmax=vmax)
ax[3,1].imshow(SR_4nsq_in2, vmin=0, vmax=vmax)
ax[3,2].imshow(SR_4nsq_out, vmin=0, vmax=vmax)
ax[3,3].imshow(sum_SR_4nsq, vmin=0, vmax=vmax)

fig.tight_layout()
fig.savefig("UN_Spin_Response_N={0}.pdf".format(param_ind), dpi=150)
fig.savefig("UN_Spin_Response_N={0}.png".format(param_ind), dpi=150)


# In[ ]:


fig, ax = plt.subplots(4,4, figsize=(10,10))

ax[0,0].imshow(jnp.log(SR_sq_in1), vmin=-5, vmax=10)
ax[0,1].imshow(jnp.log(SR_sq_in2), vmin=-5, vmax=0)
ax[0,2].imshow(jnp.log(SR_sq_out), vmin=-5, vmax=0)
ax[0,3].imshow(jnp.log(sum_SR_sq), vmin=-5, vmax=0)

ax[1,0].imshow(jnp.log(SR_3nsq_in1), vmin=-5, vmax=0)
ax[1,1].imshow(jnp.log(SR_3nsq_in2), vmin=-5, vmax=0)
ax[1,2].imshow(jnp.log(SR_3nsq_out), vmin=-5, vmax=0)
ax[1,3].imshow(jnp.log(sum_SR_3nsq), vmin=-5, vmax=0)

ax[2,0].imshow(jnp.log(SR_p3nsq_in1), vmin=-5, vmax=0)
ax[2,1].imshow(jnp.log(SR_p3nsq_in2), vmin=-5, vmax=0)
ax[2,2].imshow(jnp.log(SR_p3nsq_out), vmin=-5, vmax=0)
ax[2,3].imshow(jnp.log(sum_SR_p3nsq), vmin=-5, vmax=0)

ax[3,0].imshow(jnp.log(SR_4nsq_in1), vmin=-5, vmax=0)
ax[3,1].imshow(jnp.log(SR_4nsq_in2), vmin=-5, vmax=0)
ax[3,2].imshow(jnp.log(SR_4nsq_out), vmin=-5, vmax=0)
ax[3,3].imshow(jnp.log(sum_SR_4nsq), vmin=-5, vmax=0)

fig.tight_layout()
fig.savefig("UN_Spin_Response_log_N={0}.pdf".format(param_ind), dpi=150)
fig.savefig("UN_Spin_Response_log_N={0}.png".format(param_ind), dpi=150)


# In[ ]:


save_list("ys_sq_N={0}".format(param_ind), [ysq_out, ysq_in1, ysq_in2])
save_list("ys_3nsq_N={0}".format(param_ind), [y3nsq_out, y3nsq_in1, y3nsq_in2])
save_list("ys_p3nsq_N={0}".format(param_ind), [yp3nsq_out, yp3nsq_in1, yp3nsq_in2])
save_list("ys_4nsq_N={0}".format(param_ind), [y4nsq_out, y4nsq_in1, y4nsq_in2])


# In[ ]:




