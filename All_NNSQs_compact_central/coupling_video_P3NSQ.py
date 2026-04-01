#!/usr/bin/env python
# coding: utf-8

# In[1]:


import jax
import jax.numpy as jnp

import numpy as np
import diffrax
import optax

import time
import os
import sys
import pickle

import matplotlib.pyplot as plt

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import matplotlib.cm as cm

current_directory = os.getcwd()
parent_directory = os.path.dirname(current_directory)
print(f"Parent Directory: {parent_directory}")


sys.path.append(parent_directory)
from EPFlax.EPFlat import model as fm
from EPFlax.EPFlat import reg_model as rm
from EPFlax.EPFlat import grad, train
sys.path.remove(parent_directory)

from functools import partial


# In[2]:


import lattices
import BD_Train
import tangent_grad as tg

input_data = jnp.pi * (jnp.asarray([[0,0], [0,1], [1,0], [1,1]]) - 0.5)
target = jnp.pi * (jnp.asarray([[0], [1], [1], [0]]) - 0.5)


# In[3]:


def init_func(nn:fm.Network, seed):
    return nn.get_initial_params(seed)

def add_bias(params, variance, shape, seed = 100):
    coupling = params[0]
    bias = lattices.gaussian_field(variance, shape, seed)
    return coupling, bias

def save_list(data_nf, data):
    with open(data_nf, 'wb') as f:
        pickle.dump(data, f)

def load_data(data_nf):
    with open(data_nf, 'rb') as f:
        data = pickle.load(f)
    return data


# In[4]:


paramsL = load_data("paramsL_P3NSQ_no15")


# In[5]:


# Define hyperparameters for network
def coup_func(x, y): return -jnp.cos(x-y)
def bias_func(x, bias): return -jnp.cos(x - bias)
#def cost_func(y, target): return (1. - jnp.cos(y-target))/2
def cost_func(y, target): return -jnp.log(1. + 1e-5 + jnp.cos(y-target))

lattice_shape = [15,15]
N = lattice_shape[0] * lattice_shape[1]
input_index = jnp.asarray([[6,6], [7,10]], dtype=jnp.int32)
output_index = jnp.asarray([[10,8]], dtype=jnp.int32)

# Set the temperature
T = 1e-3
optimizer = optax.adamax(0.01)

lattice_structure = N, input_index, output_index, lattice_shape

nn_module = lattices.P3N_Square_Lattice
#nn_module = fm.Square_Lattice
#nn = nn_module(lattice_structure, coup_func, bias_func, cost_func, optimizer=optimizer)
nn = nn_module(lattice_structure, coup_func, bias_func, cost_func)


# In[13]:


from matplotlib.patches import FancyArrowPatch
def plot_lattice_W(nn:fm.Square_Lattice, lattice_shape, W, R_long, ncmap=cm.bwr, ecmap=cm.bwr, fig=None, ax=None, lim_edges=None, lim_nodes=None):
    G = nx.Graph()
    positions = {}

    # Add nodes and positions
    n, m = lattice_shape
    for i in range(n):
        for j in range(m):
            node = (i, j)
            G.add_node(node)
            positions[node] = (j, -i)  # Flip y-axis
    
    # Classify edge type
    def classify_offset(di, dj):
        if abs(di) + abs(dj) == 1:
            return "nearest"
        elif abs(di) == 1 and abs(dj) == 1:
            return "diagonal"
        elif abs(di) + abs(dj) == 2 and (di == 0 or dj == 0):
            return "nextnext"
        return "other"

    offsets = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
        (-2, 0), (2, 0), (0, -2), (0, 2)
    ]
    
    offsets_p = [
        (1, 0), (0, 1),
        (1, 1), (1,-1),
        (2, 0), (0, 2)
    ]
    
    # Add edges with signed weights
    W_ind = 0
    for coup_vec in list(nn.translation):
        for i in range(max(0, -coup_vec[0]), n - max(0,coup_vec[0])):
            for j in range(max(0, -coup_vec[1]), m - max(0,coup_vec[1])):
                w = W[W_ind][i,j]
                etype = classify_offset(coup_vec[0], coup_vec[1])
                
                if j<0 or j+int(coup_vec[1])<0: 
                    print((i,j), (i+int(coup_vec[0]),j+int(coup_vec[1])))
                G.add_edge((i,j), (i+int(coup_vec[0]),j+int(coup_vec[1])), weight=w, etype=etype)
        W_ind = W_ind+1

    # Assign potentials
    potential = {node: R_long[node] for node in G.nodes}
    node_values = list(potential.values())
    
    if lim_nodes==None:
        norm_nodes = Normalize(vmin=min(node_values), vmax=max(node_values))
    else:
        norm_nodes = Normalize(vmin=lim_nodes[0], vmax=lim_nodes[1])
    
    # Node size and color setup
    node_colors = []
    node_size = []
    for node in G.nodes:
        if node == (6, 6) or node == (7,10):
            node_colors.append("violet")
            node_size.append(50)
        elif node == (10, 8):
            node_colors.append("navy")
            node_size.append(50)
        else:
            node_colors.append("orange")
            node_size.append(5)

    # Edge visualization setup
    # Modified arc radius settings for better connection to nodes
    arc_radius = {"nearest": "arc3,rad=0.0", "diagonal": "arc3,rad=0.1", "nextnext": "arc3,rad=0.2"}
    min_width, max_width = 0.5, 5.  # Increased minimum width for better visibility
    edge_colors_by_type = {"nearest": [], "diagonal": [], "nextnext": []}
    edge_widths_by_type = {"nearest": [], "diagonal": [], "nextnext": []}
    edges_by_type = {"nearest": [], "diagonal": [], "nextnext": []}

    # Normalize around 0 for signed values
    all_weights = [d["weight"] for _, _, d in G.edges(data=True)]
    abs_max = max(abs(min(all_weights)), abs(max(all_weights)))
    abs_max = 2.
    
    if lim_edges==None:
        if min(all_weights) < 0:
            norm_edges = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
        else:
            norm_edges = TwoSlopeNorm(vmin=0, vcenter=0.5 * max(all_weights), vmax=max(all_weights))
    else:
        norm_edges = TwoSlopeNorm(vmin=lim_edges[0], vcenter=lim_edges[1], vmax=lim_edges[2])
    cmap_edges = ecmap

    # Fill edge info by type
    for u, v, d in G.edges(data=True):
        etype = d["etype"]
        edges_by_type[etype].append((u, v))
        color = cmap_edges(norm_edges(d["weight"]))
        edge_colors_by_type[etype].append(color)
        width = min_width + (max_width - min_width) * abs(d["weight"]) / abs_max
        edge_widths_by_type[etype].append(width)

    # Plot
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    
    # Draw nodes first (this will be drawn underneath the edges)
    nodes = nx.draw_networkx_nodes(
        G, positions,
        node_size=node_size,
        node_color=node_colors,
        ax=ax
    )
    
    # Create a custom edge drawer function to make edges connect properly to nodes
    # This is the key improvement to fix the edge connection issue
    def draw_edge_to_node(G, pos, edgelist, edge_color, width, style, connectionstyle, ax):
        for i, (u, v) in enumerate(edgelist):
            # Get node centers
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            
            # Draw the edge with FancyArrowPatch for better control
            arrow = FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle=connectionstyle,
                arrowstyle=style,
                mutation_scale=15,  # Controls arrowhead size
                linewidth=width[i],
                color=edge_color[i],
                shrinkA=0,  # Don't shrink from source
                shrinkB=0,  # Don't shrink from target
                zorder=0,   # Draw edges under nodes
            )
            ax.add_patch(arrow)
    
    # Draw edges by type with color + width + arc radius using our custom function
    for etype in ["nearest", "diagonal", "nextnext"]:
        if edges_by_type[etype]:  # Only process if we have edges of this type
            draw_edge_to_node(
                G, positions,
                edgelist=edges_by_type[etype],
                edge_color=edge_colors_by_type[etype],
                width=edge_widths_by_type[etype],
                style='-',
                connectionstyle=arc_radius[etype],
                ax=ax
            )
    
    # Node potential colorbar
    sm_nodes = ScalarMappable(norm=norm_nodes, cmap=ncmap)
    sm_nodes.set_array([])
    
    # Coupling strength colorbar (signed)
    sm_edges = ScalarMappable(norm=norm_edges, cmap=cmap_edges)
    sm_edges.set_array([])

    ax.set_axis_off()
    fig.tight_layout()
    return G


# In[14]:


W = jax.tree_util.tree_map(jnp.subtract, paramsL[0][0], paramsL[-1][0])
W = paramsL[-0][0]


# In[15]:


CM = jnp.ones(lattice_shape)
plot_lattice_W(nn, lattice_shape, W, CM, lim_edges=[-2,0,2])


# In[16]:


def plot_lattice_W_base(nn, lattice_shape, W, R_long, **kwargs):
    fig, ax = plt.subplots(figsize=(6, 6))
    # call your existing function
    plot_lattice_W(nn, lattice_shape, W, R_long, fig=fig, ax=ax, **kwargs)
    return fig, ax


# In[21]:


W_series = []
for params in paramsL:
    W_series.append(params[0])


# In[22]:


#W_series = [paramsL[0][0], paramsL[199][0]]


# In[ ]:


from matplotlib.animation import FuncAnimation

fig, ax = plt.subplots(figsize=(6, 6))

def update(frame_idx):
    ax.clear()  # clear previous frame

    # Redraw everything into the same fig/ax
    plot_lattice_W(nn, lattice_shape, W_series[frame_idx], CM, fig=fig, ax=ax, lim_edges=[-2,0,2])
    ax.set_title(f"Frame {frame_idx}")

# Create animation
t0 = time.time()
ani = FuncAnimation(
    fig, update,
    frames=len(W_series),
    interval=100,  # ms between frames
    repeat=True, 
    #blit=True, 
)
ani.save('param_change_P3NSQ.mp4', writer='ffmpeg', fps=20)
t1 = time.time()
print(t1-t0)


# In[ ]:




