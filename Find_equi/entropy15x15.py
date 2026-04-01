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
print(jax.__version__)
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


# In[4]:


# Define Data
input_data = np.pi * (np.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = np.pi * (np.asarray([[0], [1], [1], [0]]) - 0.5)


# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [15,15]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[1,1],[2,5]], dtype=jnp.int32)
output_index = jnp.asarray([[5,3]], dtype=jnp.int32)


lname  = "{0}x{1}".format(*lattice_shape)

print(lname)

# Set the temperature
T = 1e-3

run_params=(1000, 1e-3, 1e-6)

optimizer = optax.adam(0.01)
opt_params=(1e-5, 10000)

lattice_structure = N, input_index, output_index, lattice_shape
nn = NN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, run_params=run_params)
tnn = Tangent_NN_SQL(lattice_structure, coup_func, bias_func, cost_func, run_params=run_params)
lnn = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, run_params=run_params)

nn = NN_Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer, opt_params=opt_params)
tnn = Tangent_NN_SQL(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer, opt_params=opt_params)
lnn = fm.Square_Lattice(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer, opt_params=opt_params)

network_structure = N, jnp.arange(0,2), jnp.asarray([N-1])
dnn = fm.General_XY_Network(network_structure, coup_func, bias_func, cost_func, optimizer=optimizer, opt_params=opt_params)
params_0 = nn.get_initial_params(100)


# In[6]:


def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[7]:


NNSQ_params = load_data("NNSQ_paramsL")[-1]
SQ_params = load_data("SQ_paramsL")[-1]


# In[8]:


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


# In[109]:


seeds = jnp.arange(0,10000)
y_lnn = scan_for_equi(input_data, seeds, SQ_params, lnn)
y_nn = scan_for_equi(input_data, seeds, NNSQ_params, nn)


# 

# In[61]:


def get_s_from_y(y):
    return jnp.concatenate((jnp.cos(y), jnp.sin(y)), axis=-1)


# In[62]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import umap


# In[63]:


def umap_y(y, seed=100):
    umap_reducer = umap.UMAP(n_components=2)
    s = jax.vmap(get_s_from_y)(y)
    y_umap = umap_reducer.fit_transform(jax.vmap(jnp.concatenate, (0))(s))
    return y_umap


# In[64]:


t0 = time.time()
yu_nnsq = []
yu_sq = []
for k in range(4):
    yu_sq.append(umap_y(y_lnn[k]))
    yu_nnsq.append(umap_y(y_nn[k]))
t1 = time.time()
print(t1-t0)


# In[65]:


fig, ax = plt.subplots(1,4, figsize=(10,3))
for k in range(4):
    ax[k].scatter(yu_sq[k][:,0], yu_sq[k][:,1], s=0.1, color='black')
    
fig.savefig(lname+"SQ_UMAP.pdf", dpi=150)
fig.savefig(lname+"SQ_UMAP.png", dpi=150)


# In[66]:


fig, ax = plt.subplots(1,4, figsize=(10,3))
for k in range(4):
    ax[k].scatter(yu_nnsq[k][:,0], yu_nnsq[k][:,1], s=0.1, color='black')
    
fig.savefig(lname+"NNSQ_UMAP.pdf", dpi=150)
fig.savefig(lname+"NNSQ_UMAP.png", dpi=150)


# In[85]:


@jax.jit
def y_distance(y1, y2):
    return jnp.sum(1-jnp.cos(y1-y2))

@jax.jit
def count_y(y0, y, tol=1e-3):
    dist_L = jax.vmap(y_distance, (0,None))(y, y0)
    return jnp.sum(dist_L < tol)

def get_entropy(y, tol=1e-3, size_set=1000):
    N = y.shape[0]
    p_list = []
    N_set = N//size_set
    for k in range(0,N_set):
        p_list.append(jax.vmap(count_y, (0,None,None))(y[k*size_set:min(N, (k+1)*size_set)], y, tol)/N)
    p_list = jnp.asarray(p_list)
    return jnp.sum(jnp.log(p_list))/N


# In[110]:


def get_Ws(inds, nf):
    params = load_data(nf)
    pl = []
    for ind in inds:
        pl.append(params[ind])
    return pl

inds = np.arange(0, 20000+1, 100)
t0 = time.time()
NNSQ_paramsL = get_Ws(inds, lname+"NNSQ_paramsL")
SQ_paramsL = get_Ws(inds, lname+"SQ_paramsL")
t1 = time.time()
print(t1-t0)


# In[118]:


N_scan = 100000
ll = jnp.arange(0,N_scan)*10

sq_entropy = []
nnsq_entropy = []

for k in range(len(inds)):
    t0 = time.time()
    NNSQ_params = NNSQ_paramsL[k]
    SQ_params = SQ_paramsL[k]
    t1 = time.time()
    seeds = ll*np.random.randint(0, 1000000)
    y_lnn = scan_for_equi(input_data, seeds, SQ_params, lnn)
    y_nn = scan_for_equi(input_data, seeds, NNSQ_params, nn)
    t2 = time.time()
    sq_entropy.append(jax.vmap(get_entropy, (0,None))(y_lnn, 1e-6))
    nnsq_entropy.append(jax.vmap(get_entropy, (0,None))(y_nn, 1e-6))
    t3 = time.time()
    print(seeds)
    print(inds[k], t1-t0, t2-t1, t3-t2)


# In[112]:


sq_entropy = np.asarray(sq_entropy)
nnsq_entropy = np.asarray(nnsq_entropy)

save_list(lname+"sq_entropy", sq_entropy)
save_list(lname+"nnsq_entropy", nnsq_entropy)

fig, ax = plt.subplots()
ax.plot(-sq_entropy.mean(axis=1))
ax.plot(-nnsq_entropy.mean(axis=1))
    
fig.savefig(lname+"Entropy.pdf", dpi=150)
fig.savefig(lname+"Entropy.png", dpi=150)
# In[117]:


# In[ ]:





# In[ ]:




