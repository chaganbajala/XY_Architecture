import jax.numpy as jnp

data = {}
data.update({"5x5": (25, jnp.asarray([[4,1], [1,3]]), jnp.asarray([[2,2]]), [5,5])})
data.update({"6x6": (36, jnp.asarray([[4,1], [1,3]]), jnp.asarray([[2,2]]), [6,6])})
data.update({"8x8": (64, jnp.asarray([[2,2], [6,3]]), jnp.asarray([[4,5]]), [8,8])})
data.update({"10x10": (100, jnp.asarray([[4,2], [8,8]]), jnp.asarray([[2,6]]), [10,10])})

seed_list = jnp.arange(0, 1000)
N_global_list = jnp.arange(0, 50, 1)
N_epoch = 3000

save_dir = "/ptmp/qinwang/notebooks/Lattice_and_Graph/BDSN_em3_Ne3000_params"
#save_dir='./'

suffix_list = []
for N in N_global_list:
    suffix_list.append("NG={0}".format(N))
