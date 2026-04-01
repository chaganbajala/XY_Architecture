import jax
import jax.numpy as jnp

import numpy as np
import diffrax
import optax

import os
import sys

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import grad
sys.path.remove(parent_directory)

import jax.numpy as jnp
from functools import partial

# Introduce disturbance into the system
# Disturb (some) of the input nodes, others unchanged
from functools import partial

class Perturb_Input_Lattice:
    def __init__(self, nn:fm.Network, ind_fixed=[], dy = 0, run_params=(1000, 1e-6, 1e-3), opt_params=(1e-8, 50000), optimizer = None):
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
    