# %%
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

import jax
import jax.numpy as jnp

import time
import pickle

import networks

from networks import init_func, train_func, grad_method, load_data, save_list, N_case
from networks import get_tl44_E as get_tnn

# %%
tnn, task_name = get_tnn()
v_params_0 = jax.vmap(init_func, (None,0))(tnn, jnp.arange(0,N_case)*100)

# %%
costL, paramsL = jax.vmap(train_func, (None,0,None))(tnn, v_params_0, grad_method)

# %%
save_list("costL_" + task_name, costL)
save_list("paramsL_" + task_name, paramsL)




