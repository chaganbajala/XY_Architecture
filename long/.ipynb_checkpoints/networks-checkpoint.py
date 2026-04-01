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

sys.path.append(parent_directory)
import EPFlax
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

import jax.numpy as jnp
from functools import partial

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data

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
        
        self.create_folder(dir_params)
        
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
            
            if (k+1)%1000==0: 
                save_list(directory + "/" + dir_params + "/params_{0}-{1}".format(k//1000*1000, k), paramsL)
                del paramsL
                paramsL = []
            
            if show_process:
                print(k, "current cost = ", cost, "thermolization time:", t1-t0, "update time:", t2-t1)
            
        return np.asarray(costL)

#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
#===============================================================Perturbations=============================================================================
    
# Introduce disturbance into the system
# Disturb (some) of the input nodes, others unchanged
from functools import partial

class Perturb_Input_Lattice:
    def __init__(self, nn:fm.Network, ind_fixed=[], dy = 0, run_params=(1000, 1e-6, 1e-3), opt_params=(1e-8, 20000), optimizer = None):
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
    
    
class Force_Perturb_Lattice(Perturb_Output_Lattice):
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
    
class Perturb_Lattice(Force_Perturb_Lattice):
    
    def __init__(self, nn: fm.Network, ind_fixed=[], input_index=[], dy=0, run_params=(1000, 0.000001, 0.001), opt_params=(1e-8, 20000), optimizer=None):
        super().__init__(nn, ind_fixed, dy, run_params, opt_params, optimizer)
        self.input_index = input_index
        
        self.input_mask = jnp.ones(nn.input_mask.shape)
        self.input_mask = self.input_mask.at[input_index[:,0], input_index[:,1]].set(0.)
        
    def total_force(self, t, y, target, params, dy=0):
        F = super().total_force(t, y, target, params, dy)
        return F * self.input_mask
    
    def get_initial_state(self, N_fold, input_data, seed):
        rng = jax.random.PRNGKey(seed)
        data_seeds = jax.random.randint(rng, shape=(N_fold,), minval=0, maxval=1000000000)
        y0 = jax.vmap(self.nn.get_initial_state, (None, 0))(input_data, data_seeds)
        
        return jnp.concatenate(y0)
    
    
    def __call__(self, N_fold, params, input_data, seed):
        N_data = input_data.shape[0]
        def reshape_res(y0, N_fold=N_fold, N_data=N_data):
            return jnp.transpose(y0.reshape(N_fold, N_data, *y0.shape[1:]), axes=[1,0,2,3])
        
        N_data = input_data.shape[0]
        target_x = jnp.zeros(N_fold*N_data, dtype=jnp.float32)
        target_y = jnp.ones(N_fold*N_data, dtype=jnp.float32) * jnp.pi/2
        y0 = self.get_initial_state(N_fold, input_data, seed)
        y_equi = self.thermalize_network_opt(y0, target_x, params)
        py_x = self.thermalize_network_opt(y_equi, target_x, params, self.dy)
        py_y = self.thermalize_network_opt(y_equi, target_y, params, self.dy)
        
        #return reshape_res(y0), reshape_res(y_equi), reshape_res(py_x), reshape_res(py_y)
        return y0, y_equi, py_x, py_y
    
    '''
    
    def __call__(self, N_fold, params, input_data, seed):
        y0 = self.get_initial_state(N_fold, input_data, seed)
        y_equi = self.thermalize_network_opt(y0, params)
        y_perturb = self.thermalize_network_opt(y_equi, params, self.dy)
        
        N_data = input_data.shape[0]
        
        def reshape_res(y0, N_fold=N_fold, N_data=N_data):
            return jnp.transpose(y0.reshape(N_fold, N_data, *y0.shape[1:]), axes=[1,0,2,3])
        
        return reshape_res(y0), reshape_res(y_equi), reshape_res(y_perturb)
        
    '''