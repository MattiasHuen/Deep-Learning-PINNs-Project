# import numpy as np
# import matplotlib.pyplot as plt

# L = 1
# alpha = 1

# def u(x,t):
#     return np.sin(np.pi*x/L)*np.exp(-alpha*(np.pi/L)**2*t)

# x_underlying_funk_time = np.arange(0.0, 1.0, 0.01 )
# diffrent_starting_positions = np.arange(0.0, 1.0, 0.2)

# time = np.arange(0.0, 1.0, 0.1 )

# for j in range(len(diffrent_starting_positions)):
#     out = []
#     for i in range(len(time)):
#         out.append(u(diffrent_starting_positions[j], time[i]))
#     plt.plot(time, out , 'bo', markersize=6)
#     plt.plot(x_underlying_funk_time, u(diffrent_starting_positions[j], x_underlying_funk_time), label= f"postion, {diffrent_starting_positions[j]}")



# plt.legend()
# plt.title("title")
# plt.xlabel("time")
# plt.ylabel("temp")
# plt.show()


import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import LBFGS
torch.manual_seed(42)
np.random.seed(42)


L = 1              # m
alpha = 2.3*10**(-5)           # m^2/s, iron
T = 3600               # s 
t = np.linspace(0, T, 100)



#%% Sample some points
n = 20
t_range = np.linspace(0, T, n)
x_range = np.linspace(0, L, n)
x_col, t_col = np.meshgrid(x_range, t_range)

# plt.scatter(x_col, t_col, s=8, color="black", alpha=0.3, label="Training data")
# plt.show()
# print(x_col)


x_IC3  = np.arange(0, L, n)
#x_IC3_tensor = torch.tensor(x_IC3/L, dtype=torch.float32).unsqueeze(1)
x_IC3_tensor = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)

# temp = np.sin(np.pi * x / L) * np.exp(-alpha * (np.pi / L)**2 * t)
# print(temp)


#%% Neural network
x_plot = np.arange(0.0, 1.0, 0.01)
x_plot_tensor = torch.tensor(x_plot, dtype=torch.float32).unsqueeze(1)
t_col_tensor = torch.tensor(np.concatenate(t_col)/T,   dtype=torch.float32).unsqueeze(1)
x_col_tensor = torch.tensor(np.concatenate(x_col)/L,   dtype=torch.float32).unsqueeze(1)
#input_tensor = torch.cat([x_tensor, t_tensor], dim =1 )
#temp_tensor = torch.tensor(temp, dtype=torch.float32).unsqueeze(1)
n_zeros_tensor = torch.zeros(n,1)
x_tensorIC1 = n_zeros_tensor
t_tensorIC1 = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)
n_Ls_tensor = torch.full((n,1),L)
x_tensorIC2 = n_Ls_tensor
t_tensorIC2 = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)
tensorIC3 = n_zeros_tensor
#_train_pyhs =  torch.tensor(np.random.uniform(0, 1, n*n), dtype=torch.float32).unsqueeze(1)



class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 20),
            nn.Tanh(),
            nn.Linear(20,10),
            nn.Tanh(),
            nn.Linear(10, 1),
        )
    def forward(self, x ,t ):
        x = torch.concat([x,t], dim=1)
        return self.net(x)


lossIC1_list = []
lossIC2_list = []
lossIC3_list = []
lossPhys_list = []
beta = alpha * T / L**2 # since normelisted data

def my_loss(model, x, t):
    #loss = torch.mean((model(x, t) - target)**2)
    lossIC1 = torch.mean(model(x_tensorIC1, t_tensorIC1)**2)
    lossIC2 = torch.mean(model(x_tensorIC2, t_tensorIC2)**2)
    lossIC3 = torch.mean((model(x_IC3_tensor, tensorIC3) - torch.sin(np.pi*x_IC3_tensor/L))**2)

    t = t.detach().clone().requires_grad_(True)
    x = x.detach().clone().requires_grad_(True)

    u = model(x, t)
    dudx = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    dduddx = torch.autograd.grad(dudx, x, grad_outputs=torch.ones_like(dudx), create_graph=True)[0]
    dudt = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    loss_phys =  torch.mean((dudt - beta* dduddx)**2)
    lossIC1_list.append(lossIC1.detach().numpy().squeeze())
    lossIC2_list.append(lossIC2.detach().numpy().squeeze())
    lossIC3_list.append(lossIC3.detach().numpy().squeeze())
    lossPhys_list.append(loss_phys.detach().numpy().squeeze())

    # print("IC1: ", lossIC1)
    # print("IC2: ", lossIC2)
    # print("IC3: ", lossIC3)
    # print("Phys: ", loss_phys)
    return 1*lossIC1 + 1*lossIC2 + 1*lossIC3 + 1*loss_phys 

EPOCHS, LR = 250, 1e-2
model     = NeuralNet()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

#print('model output', model(tensorIC1).detach().numpy())

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    loss = my_loss(model, x_col_tensor, t_col_tensor)
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        nn_output = model(x_col_tensor, t_col_tensor).numpy().squeeze()


### lost 10^-4 

EPOCHS2, LR2 = 100, 1e-2
optimizer = LBFGS(model.parameters(), lr=0.8, max_iter=20,
                  history_size=100, line_search_fn='strong_wolfe',
                  tolerance_grad=1e-11, tolerance_change=1e-13)

def closure():
    optimizer.zero_grad()
    loss = my_loss(model, x_col_tensor, t_col_tensor)
    loss.backward()
    return loss

for epoch in range(EPOCHS2):
    loss = optimizer.step(closure)
    # optimizer.zero_grad()
    # loss = my_loss(model, x_col_tensor, t_col_tensor)
    # loss.backward()
    # loss = optimizer.step(closure)
    #optimizer.step()

    with torch.no_grad():
        nn_output = model(x_col_tensor, t_col_tensor).numpy().squeeze()

## loss 10 ^-6

x_plot = range(len(lossIC1_list))
print(len(lossIC1_list))

plt.subplots()
plt.plot(x_plot,lossIC1_list, label="IC1")
plt.plot( x_plot, lossIC2_list, label="IC2")
plt.plot( x_plot, lossIC3_list, label="IC3")
plt.plot( x_plot, lossPhys_list, label="fys")
plt.ylim(0,0.1)

plt.show()


# # fig
model_t = np.linspace(0, T, n*n)
model_x = np.linspace(0, L, n*n)
positions = [0, L*0.3, L*0.5, L*0.75, L*0.9]


fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(model_x, nn_output, label="Neural network")
ax.set_xlabel("t [s]")
ax.set_ylabel("x(t) [m]")
ax.legend()
plt.tight_layout()


fig, ax = plt.subplots(figsize=(8, 5))
for tt, c in zip(positions, ["C0", "C1", "C2", "C3", "C4"]):
    tin = torch.tensor(model_t / T, dtype=torch.float32).unsqueeze(1)
    xin = torch.full_like(tin, tt / L)
    with torch.no_grad():
        nn_out = model(xin, tin).numpy().squeeze()
    exact = (np.sin(np.pi * tt / L)* np.exp(-alpha * (np.pi / L)**2 * model_t))
    ax.plot(model_t/3600, nn_out, color=c,
            label=f"NN, x = {tt:.2f} m")
    ax.plot(model_t/3600, exact, "--", color=c, alpha=1.0, linewidth=2)
#ax.scatter(t/3600, temp, s=8, color="black", alpha=0.3, label="Training data")
ax.set_xlabel("Time [h]")
ax.set_ylabel("Temperature [K]")
ax.set_title("NN (solid) vs exact solution (dashed)")
ax.legend()
plt.tight_layout()
plt.show()

# # fig, ax = plt.subplots(figsize=(8, 5))
# # ax.plot(model_x, nn_output, label="Neural network")
# # ax.set_xlabel("t [s]")
# # ax.set_ylabel("x(t) [m]")
# # ax.legend()
# # plt.tight_layout()
# # plt.show()


# # model_x = np.linspace(0, L, 200)
# # times = [0, T/4, T/2, T]

# # fig, ax = plt.subplots(figsize=(8, 5))
# # for tt, c in zip(times, ["C0", "C1", "C2", "C3"]):
# #     xin = torch.tensor(model_x / L, dtype=torch.float32).unsqueeze(1)
# #     tin = torch.full_like(xin, tt / T)
# #     with torch.no_grad():
# #         nn_out = model(xin, tin).numpy().squeeze()
# #     exact = np.sin(np.pi * model_x / L) * np.exp(-alpha * (np.pi / L)**2 * tt)
# #     ax.plot(model_x, nn_out, color=c, label=f"NN, t = {tt/3600:.2f} h")
# #     ax.plot(model_x, exact, "--", color=c, alpha=0.6)

# # ax.scatter(x, temp, s=8, color="black", alpha=0.3, label="Training data")
# # ax.set_xlabel("x [m]")
# # ax.set_ylabel("Temperature [K]")
# # ax.set_title("NN (solid) vs exact solution (dashed)")
# # ax.legend()
# # plt.tight_layout()
# # plt.show()

# # --- Loss curve ---
# # plt.figure(figsize=(6, 4))
# # plt.semilogy(loss)
# # plt.xlabel("Epoch")
# # plt.ylabel("MSE loss")
# # plt.tight_layout()
# # plt.show()