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
torch.manual_seed(42)
np.random.seed(42)


L = 1              # m
alpha = 0.0001            # m^2/s, iron
T = 3600               # s 
t = np.linspace(0, T, 100)

# x_vals = [0*L, 0.3*L, 0.5*L, 0.75*L, 0.9*L]   # m

# fig, ax = plt.subplots(figsize=(8, 5))
# for i in x_vals:
#     temp = np.sin(np.pi * i / L) * np.exp(-alpha * (np.pi / L)**2 * t)
#     ax.plot(t, temp, label=f"x = {i} m")

# ax.set_xlabel("Time [s]")
# ax.set_ylabel("Temperature [K]")
# ax.legend(loc = "upper right")
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()


#%% Sample some points
n = 200
t = np.random.uniform(0, T, n)
x  = np.random.uniform(0, L*(3/5), n)
x_IC3  = np.arange(0, L, n)
x_IC3_tensor = torch.tensor(x_IC3/L, dtype=torch.float32).unsqueeze(1)

temp = np.sin(np.pi * x / L) * np.exp(-alpha * (np.pi / L)**2 * t)
print(temp)


#%% Neural network
model_x = np.arange(0.0, 1.0, 0.01)
model_x_tensor = torch.tensor(model_x, dtype=torch.float32).unsqueeze(1)
t_tensor = torch.tensor(t/T,   dtype=torch.float32).unsqueeze(1)
x_tensor = torch.tensor(x/L,   dtype=torch.float32).unsqueeze(1)
#input_tensor = torch.cat([x_tensor, t_tensor], dim =1 )
temp_tensor = torch.tensor(temp, dtype=torch.float32).unsqueeze(1)
n_zeros_tensor = torch.zeros(n,1)
tensorIC1 = n_zeros_tensor
n_Ls_tensor = torch.full((n,1),L)
tensorIC2 = n_Ls_tensor
tensorIC3 = n_zeros_tensor
x_train_pyhs =  torch.tensor(np.random.uniform(0, 1, n), dtype=torch.float32).unsqueeze(1)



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


def my_loss(model, x, t, target):
    loss = torch.mean((model(x, t) - target)**2)
    lossIC1 = torch.linalg.norm(model(tensorIC1, t))
    lossIC2 = torch.linalg.norm(model(tensorIC2, t))
    lossIC3 = torch.linalg.norm(model(x_train_pyhs, tensorIC3) - torch.sin(np.pi*x_IC3_tensor/L))

    #print("input:", input)
    t = t.detach().clone().requires_grad_(True)
    x = x.detach().clone().requires_grad_(True)

    u = model(x, t)
    dudx = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    dduddx = torch.autograd.grad(dudx, x, grad_outputs=torch.ones_like(dudx), create_graph=True)[0]
    dudt = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    loss_phys =  torch.linalg.norm(dudt - alpha* dduddx)
    
    # x = model(t)
    # dx = torch.autograd.grad(x, t, grad_outputs=torch.ones_like(x), create_graph=True)[0]
    # ddx = torch.autograd.grad(dx, t, grad_outputs=torch.ones_like(dx), create_graph=True)[0]
    #loss.backward()
    #loss_phys =  np.linalg.norm(t.grad - alpha* x.grad.grad)
    print("loss: ", loss)
    print("IC1: ", lossIC1)
    print("IC2: ", lossIC2)
    print("IC3: ", lossIC3)
    print("Phys: ", loss_phys)
    return 100000*loss + lossIC1 + 10*lossIC2 + lossIC3 + 2*loss_phys 

EPOCHS, LR = 5000, 1e-2
model     = NeuralNet()
#loss_fn   = my_loss() #nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

#print('model output', model(tensorIC1).detach().numpy())

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    loss = my_loss(model, x_tensor, t_tensor, temp_tensor)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    nn_output = model(x_tensor, t_tensor).numpy().squeeze()

# # fig
# fig, ax = plt.subplots(figsize=(8, 5))
# ax.plot(input_tensor, nn_output, label="Neural network")
# ax.set_xlabel("t [s]")
# ax.set_ylabel("x(t) [m]")
# ax.legend()
# plt.tight_layout()
# plt.show()

model_x = np.linspace(0, L, 200)
times = [0, T/4, T/2, T]

fig, ax = plt.subplots(figsize=(8, 5))
for tt, c in zip(times, ["C0", "C1", "C2", "C3"]):
    xin = torch.tensor(model_x / L, dtype=torch.float32).unsqueeze(1)
    tin = torch.full_like(xin, tt / T)
    with torch.no_grad():
        nn_out = model(xin, tin).numpy().squeeze()
    exact = np.sin(np.pi * model_x / L) * np.exp(-alpha * (np.pi / L)**2 * tt)
    ax.plot(model_x, nn_out, color=c, label=f"NN, t = {tt/3600:.2f} h")
    ax.plot(model_x, exact, "--", color=c, alpha=0.6)

ax.scatter(x, temp, s=8, color="black", alpha=0.3, label="Training data")
ax.set_xlabel("x [m]")
ax.set_ylabel("Temperature [K]")
ax.set_title("NN (solid) vs exact solution (dashed)")
ax.legend()
plt.tight_layout()
plt.show()

# --- Loss curve ---
# plt.figure(figsize=(6, 4))
# plt.semilogy(loss)
# plt.xlabel("Epoch")
# plt.ylabel("MSE loss")
# plt.tight_layout()
# plt.show()