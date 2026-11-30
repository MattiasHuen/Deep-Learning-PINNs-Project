import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
N_POINTS = 10


m = 1
k = 500
mu = 5
delta = mu/(2*m)
w_0 = np.sqrt(k)
w = np.sqrt(w_0**2 - delta**2 )
phi = np.arctan(-delta/w)
A = 1/(2*np.cos(phi))





t = np.sort(np.random.uniform(0, 0.5, N_POINTS))
y_data = np.exp(-delta*t)*(2*A*np.cos(phi+w*t))

print(t, y_data)


model_x = np.arange(0.0, 1.0, 0.01)
model_x_tensor = torch.tensor(model_x, dtype=torch.float32).unsqueeze(1)
t_tensor = torch.tensor(t, dtype=torch.float32).unsqueeze(1)
y_tensor = torch.tensor(y_data, dtype=torch.float32).unsqueeze(1)


# neural network 
class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 10),  # 10 nodes maybe better with more?? 
            nn.Tanh(),
            nn.Linear(10, 1),  
        )                      

    def forward(self, x):
        return self.net(x)

EPOCHS    = 5000
LR        = 5e-3

model = NeuralNet()





# loss_fn = nn.MSELoss()

# optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# for epoch in range(EPOCHS):
#             optimizer.zero_grad()
#             loss = loss_fn(model(t_tensor), y_tensor)
#             loss.backward()
#             optimizer.step()

# with torch.no_grad():
#         output = model(model_x_tensor).numpy().squeeze()
#         plt.plot(model_x, output, alpha=0.5, linewidth=1)



plt.plot(t,y_data)
#plt.show()

lambda_fys = 1
lamda_IC1 = 1
lamda_IC2 = 1

weight1, bias1, weight2, bias2 = model.parameters()
weight1, bias1, weight2, bias2 = np.array(weight1.tolist()), np.array(bias1.tolist()), np.array(weight2.tolist()), np.array(bias2.tolist())
print("weigt1: ", weight1)

t = 10

def lost_IC2(w1, b1, w2, b2):
    return (w2 @ w1 *(1- np.tanh(w1* t + b1)))**2

def lost_IC1(w1, b1, w2, b2):
    return ((w2 @ np.tanh(w1*t+ b1) + b2) - 1)**2

def lost_fysiks(w1, b1, w2, b2):
      diff2 = -2 * w2 @ w1 * w1 * np.tanh(w1 * t + b1)*(1- np.tanh(w1*t + b1)**2)
      print("diff2 shape: ", diff2.shape)
      diff1 = w2 @ w1 * (1- np.tanh(w1* t + b1))
      print("diff1 shape: ", diff1.shape)
      diff0 = w2 @ np.tanh(w1*t+ b1) + b2
      print("diff0 shape: ", diff0.shape)
      return (diff2 + mu*diff1 + k*diff0)**2

def lostfunk(w1, b1, w2, b2):
    return lost_fysiks(w1, b1, w2, b2) + lamda_IC1*lost_IC1(w1, b1, w2, b2) + lamda_IC2*lost_IC2(w1, b1, w2, b2)

epsilon = 1.0 * 10**(-5)

#print((lostfunk(weight1+ epsilon, bias1, weight2, bias2) - lostfunk(weight1+ epsilon, bias1, weight2, bias2))/ 2*epsilon)
print("lost_IC2: ", lost_IC2(weight1+ epsilon, bias1, weight2, bias2).shape)
print("lost_IC1: ", lost_IC1(weight1+ epsilon, bias1, weight2, bias2).shape)
print("lost_fysiks: ", lost_fysiks(weight1+ epsilon, bias1, weight2, bias2).shape)
print("weight1 ", weight1.shape)
print("weight2", weight2.shape)


#\ddot{x}(t) = -2 \sum_k w_k^{(2)} (w_k^{(1)})^2 T_k S_k