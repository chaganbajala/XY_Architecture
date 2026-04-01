# These are the hyper parameters for the training
N_case = 500
N_epoch = 1000
beta = 0.1
learning_rate = 0.1
runtime = 1000
rtol = 1e-3
atol = 1e-6

batch_size = 4
M_init = 1

sample_method_list = ['full', 'mini_batch', 'random_init_mini_batch']

grad_params = beta, runtime, rtol, atol
sample_args = sample_method_list[0], batch_size, M_init

def init_func(nn, seed):
    return nn.get_initial_params(seed)

def train_func(nn, params_0, grad_method, trainer, input_data, target):
    train_task = trainer(grad_method, nn, params_0)
    costL, paramsL = train_task.train(N_epoch, learning_rate, input_data, target, show_process=True)
    return costL, paramsL

def show_hps():
    print("N_epoch={0}".format(N_epoch))
    print("sample method={0}, batch_size={1}, M_init={2}".format(*sample_args))