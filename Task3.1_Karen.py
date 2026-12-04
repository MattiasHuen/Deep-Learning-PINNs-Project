import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import LBFGS
torch.manual_seed(69)
np.random.seed(69)


L = 1              # m
alpha = 2.3*10**(-5)           # m^2/s, iron
T = 3600               # s 
t = np.linspace(0, T, 100)



#%% Sample some points
n = 20
t_range = np.linspace(0, T, n)
x_range = np.linspace(0, L, n)
x_col, t_col = np.meshgrid(x_range, t_range)


x_IC3_tensor = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)


x_plot = np.arange(0.0, 1.0, 0.01)
x_plot_tensor = torch.tensor(x_plot, dtype=torch.float32).unsqueeze(1)
t_col_tensor = torch.tensor(np.concatenate(t_col)/T,   dtype=torch.float32).unsqueeze(1)
x_col_tensor = torch.tensor(np.concatenate(x_col)/L,   dtype=torch.float32).unsqueeze(1)
n_zeros_tensor = torch.zeros(n,1)
x_tensorIC1 = n_zeros_tensor
t_tensorIC1 = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)
n_Ls_tensor = torch.full((n,1),L)
x_tensorIC2 = n_Ls_tensor
t_tensorIC2 = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)
x_IC3_tensor = torch.tensor(x_range, dtype=torch.float32).unsqueeze(1)
t_tensorIC3 = n_zeros_tensor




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
    lossIC1 = torch.mean(model(x_tensorIC1, t_tensorIC1)**2)
    lossIC2 = torch.mean(model(x_tensorIC2, t_tensorIC2)**2)
    lossIC3 = torch.mean((model(x_IC3_tensor, t_tensorIC3) - torch.sin(np.pi*x_IC3_tensor/L))**2)

    t = t.detach().clone().requires_grad_(True)
    x = x.detach().clone().requires_grad_(True)

    u = model(x, t)
    dudx = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    dduddx = torch.autograd.grad(dudx, x, grad_outputs=torch.ones_like(dudx), create_graph=True)[0]
    dudt = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]

    loss_phys =  torch.mean((dudt - beta* dduddx)**2)

    return 1*lossIC1 + 1*lossIC2 + 1*lossIC3 + 1*loss_phys , lossIC1, lossIC2, lossIC3, loss_phys

EPOCHS, LR = 5000, 1e-2
model     = NeuralNet()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


for epoch in range(EPOCHS):
    optimizer.zero_grad()
    loss, lossIC1, lossIC2, lossIC3, loss_phys = my_loss(model, x_col_tensor, t_col_tensor)
    loss.backward()
    optimizer.step()
    lossIC1_list.append(lossIC1.detach().numpy().squeeze())
    lossIC2_list.append(lossIC2.detach().numpy().squeeze())
    lossIC3_list.append(lossIC3.detach().numpy().squeeze())
    lossPhys_list.append(loss_phys.detach().numpy().squeeze())

    with torch.no_grad():
        nn_output = model(x_col_tensor, t_col_tensor).numpy().squeeze()
print(lossIC1_list[-1]+ lossIC2_list[-1] + lossIC3_list[-1] + lossPhys_list[-1])

### lost 10^-4 

EPOCHS2, LR2 = 2000, 1e-2
optimizer = LBFGS(model.parameters(), lr=0.8, max_iter=20,
                  history_size=100, line_search_fn='strong_wolfe',
                  tolerance_grad=1e-11, tolerance_change=1e-13)

def closure():
    optimizer.zero_grad()
    loss, _, _, _, _ = my_loss(model, x_col_tensor, t_col_tensor)
    loss.backward()
    return loss

for epoch in range(EPOCHS2):
    loss = optimizer.step(closure)
    with torch.enable_grad():
        _, lossIC1, lossIC2, lossIC3, loss_phys = my_loss(
            model, x_col_tensor, t_col_tensor
        )
    lossIC1_list.append(lossIC1.detach().numpy().squeeze())
    lossIC2_list.append(lossIC2.detach().numpy().squeeze())
    lossIC3_list.append(lossIC3.detach().numpy().squeeze())
    lossPhys_list.append(loss_phys.detach().numpy().squeeze())

    with torch.no_grad():
        nn_output = model(x_col_tensor, t_col_tensor).numpy().squeeze()
print(lossIC1_list[-1]+ lossIC2_list[-1] + lossIC3_list[-1] + lossPhys_list[-1])

## loss 10 ^-6

x_plot = range(len(lossIC1_list))
print(len(lossIC1_list))

loss_total = np.array(lossIC1_list) + np.array(lossIC2_list) +  np.array(lossIC3_list) + np.array(lossPhys_list)

plt.subplots()
plt.plot(x_plot,lossIC1_list, label="IC1")
plt.plot( x_plot, lossIC2_list, label="IC2")
plt.plot( x_plot, lossIC3_list, label="IC3")
plt.plot( x_plot, lossPhys_list, label="fys")
plt.plot( x_plot, loss_total, label="total loss")
plt.xlabel("epochs")
plt.ylabel("L2-error")
plt.title("loss functions")
plt.legend()
#plt.ylim(0,0.05)
plt.yscale('log')
plt.show()


# # fig
model_t = np.linspace(0, T, n*n)
model_x = np.linspace(0, L, n*n)
positions = [0, L*0.3, L*0.5, L*0.75, L*0.9]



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
ax.set_xlabel("Time (h)")
ax.set_ylabel("Temperature")
ax.set_title("NN (solid) vs exact solution (dashed)")
ax.legend()
plt.tight_layout()
plt.show()


