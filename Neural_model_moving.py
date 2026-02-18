import torch
import torch.nn as nn
import os
import sys
from torch.optim import optimizer
import matplotlib.pyplot as plt
from physics_filter import Physics_neural_filter, generate_batch


# ѕараметры данных
NUM_POINTS = 10       #  оличество точек в одной траектории
NOISE_STD = 2**2       # —тандартное отклонение шума (насколько "размыты" точки), дисперси€
MEAN = 0.0             # —мещение шума, математическое ожидание
DATA_RANGE = [-1, 1]   # ƒиапазон, в котором генерируютс€ координаты
IS_NOISE_IN_NN = True

learninggate = 2e-5      # —корость обучени€
NUM_EPOCHS = 30001        #  оличество эпох обучени€

BATCH_SIZE = 2000        # –азмер пакета данных дл€ одной итерации обучени€; 90 на 10 дел€тс€ все траектории



def progress_bar(iteration, total, prefix="", suffix="", length=60):
    # iteration - текущий шаг
    # total     - общее число шагов
    # length    - длина полоски
    percent = iteration / total
    filled_len = int(length*percent)
    bar = "#" * filled_len + "-" * (length - filled_len)
    sys.stdout.write(f"\r{prefix} |{bar}| {percent*100:3.2f}% {suffix}")
    sys.stdout.flush()
    if iteration == total: print()
    pass

def select_npz_console(directory="."):
    files = [f for f in os.listdir(directory) if f.endswith(".pt")] # f.endswith(".npz")
    if not files:
        print("No .pt files")
        return None

    print("Choose file:")
    for i, f in enumerate(files):
        print(f"[{i}] {f}")

    idx = int(input("Input num: "))
    return files[idx]

def generate_line_batch(B: int,
                        N: int,
                        dt: float = 1.0):
    
    x0 = torch.rand(B,1) * NOISE_STD + MEAN
    y0 = torch.rand(B,1) * NOISE_STD + MEAN
    vx = torch.rand(B,1) * (NOISE_STD / 4)
    vy = torch.rand(B,1) * (NOISE_STD / 4)
    ax = torch.rand(B,1) * (NOISE_STD / 10) + MEAN / 2
    ay = torch.rand(B,1) * (NOISE_STD / 10) + MEAN / 2

    x,y = x0,y0
    x_true = []

    for n in range(N):
        x = x + vx*dt + 0.5*ax*(dt**2)
        y = y + vy*dt + 0.5*ay*(dt**2)
        vx = vx + ax*dt
        vy = vy + ay*dt
        x_true.append(torch.stack([x,y], dim=2))

    x_true = torch.cat(x_true, dim=1)
    sigma = torch.rand(B,N,2) * (NOISE_STD / 3) + 0.05
    Z = x_true + torch.randn_like(x_true) * sigma
    # z_norm = Z / sigma
    X = torch.cat([Z,torch.ones_like(sigma)], dim=2) # sigma

    return X, x_true, sigma

def physics_step(state: torch.Tensor,
                 dt: float):
    # x,y,vx,vy,ax,ay = state.split(1,dim=1)
    x,y,vx,vy,ax,ay = state.unbind(dim=-1)

    x_new = x + vx * dt + 0.5 * ax * (dt**2)
    y_new = y + vy * dt + 0.5 * ay * (dt**2)
    vx_new = vx + ax * dt
    vy_new = vy + ay * dt

    # return torch.cat([x_new,y_new,vx_new,vy_new,ax,ay], dim=1)
    return torch.stack([x_new,y_new,vx_new,vy_new,ax,ay], dim=-1)

class Correction_LSTM(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 state_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, state_dim)
        pass

    def forward(self,
                inputs: torch.Tensor):
        # inputs shape = [B, N, 4] = [zx, zy, sigma_x, sigma_y]
        out,_ = self.lstm(inputs)
        delta = self.fc(out) # [B, N, 6]
        return delta

    pass

class Neural_Physics_Filter(nn.Module):
    def __init__(self,
                 hidden_dim: int):
        super().__init__()

        self.corrector = Correction_LSTM(input_dim=4,
                                         hidden_dim=hidden_dim,
                                         state_dim=6)
        self.s0 = nn.Parameter(torch.zeros(6))
        self.optimizer = torch.optim.Adam(self.parameters(), lr = learninggate)
        pass

    def forward(self,
                z: torch.Tensor,
                sigma: torch.Tensor,
                dt: float = 1.0):
        B,N,_ = z.shape
        # device = z.device

        delta_raw = self.corrector(z)

        scale = torch.cat([
                           sigma,
                           sigma / dt,
                           sigma / (dt**2)
                           ], dim=2)
        delta = delta_raw * scale

        state = torch.zeros(B,6,device=X.device)# self.s0.unsqueeze(0).repeat(B,1)
        states = []
        for n in range(N):
            state_pred = physics_step(state, dt)
            state = state_pred + delta[:,n]
            states.append(state.unsqueeze(1))

        states = torch.cat(states, dim=1)
        return states

    def traj_loss(self,
                  states: torch.Tensor,
                  target: torch.Tensor,
                  # z: torch.Tensor,
                  # sigma: torch.Tensor,
                  dt: float = 1.0,
                  # alpha: float = 0.1,
                  # beta: float = 0.01
                  ):
        # states: [B,N,6]
        # target: [B,N,2]

        pos = states[:,:,:2]
        # vel = states[:,:,2:4]
        acc = states[:,:,4:6]
        '''
        rmse = torch.sqrt(((pos - target)**2).mean() + 1e-10)
        # vela = (vel**2).mean()
        smooth = (acc**2).mean()
        return rmse + alpha * smooth # + beta * vela
        '''
        # -------- Measurement-aware loss --------
        lam_meas = 1.0
        meas_loss = torch.sqrt(((pos-target)**2).mean())

        # -------- Physics consistency ---------
        lam_phys = 0.6
        pred = physics_step(states[:,:-1],dt)
        phys_loss = ((states[:,1:] - pred)**2).mean()

        # ---------- Smoothness -----------
        lam_smooth = 0.1
        smooth_loss = (acc[:,1:]-acc[:,:-1]).mean()

        return lam_meas * meas_loss + lam_phys * phys_loss + lam_smooth * smooth_loss

    def train(self,
              target: torch.Tensor,
              z_meas: torch.Tensor,
              sigma_meas: torch.Tensor):
        self.optimizer.zero_grad()
        states = self.forward(z_meas,sigma_meas)
        # loss = self.traj_loss(states, target)
        loss = self.traj_loss(states, target)
        loss.backward()
        self.optimizer.step()
        return loss

    def save_model(self,
                   filename: str):
        torch.save(self.state_dict(), filename)
        print(f"\n [OK] Net has been saved: {filename}")
        pass

    def load_model(self,
                   filename: str):
        # input_dim = self.inp.in_features
        # hidden_dim = self.inp.out_features
        # output_dim = self.vel.out_features
        # model = MyLSTMModel(input_dim, hidden_dim, output_dim)
        state_dict = torch.load(filename, map_location = "cpu")
        self.load_state_dict(state_dict)
        print(f"[OK] Net has been loaded: {filename}")
        pass
    pass

if __name__ == "__main__":
     X,Y,sigma = generate_line_batch(BATCH_SIZE,NUM_POINTS)
     split = int(0.9 * len(X))
     X_train, X_test = X[:split], X[split:]
     Y_train, Y_test = Y[:split], Y[split:]
     sigma_m, sigma_test = sigma[:split], sigma[split:]

     X1,Y1,S1,C1 = generate_batch(BATCH_SIZE)
     split1 = int(0.9 * len(X1))
     X1_train, X1_test = X1[:split1], X1[split1:]
     Y1_train, Y1_test = Y1[:split1], Y1[split1:]
     S1_train, S1_test = S1[:split1], S1[split1:]
     C1_train, C1_test = C1[:split1], C1[split1:]

     a = input("Choose 0 - train net, 1 - test net: ")
     if a == "0":
         # net = Neural_Physics_Filter(hidden_dim=64)
         net = Physics_neural_filter()
         # rmse = []
         for epoch in range(NUM_EPOCHS):
             # loss = net.train(Y_train,X_train,sigma_m) # X_train[:,:,:2]
             loss = net.train(X1_train,S1_train,Y1_train,C1_train)
             # rmse.append(loss)
             progress_bar(epoch, NUM_EPOCHS, prefix="Training", suffix=f"RMSE = {loss:.6f}", length=60)
        
         net.save_model("torch_physics_filter1.1.pt")
     elif a == "1":
         count = input("how many nets: ")
         if count == "1":
             # net = Neural_Physics_Filter(hidden_dim=64)
             net = Physics_neural_filter()
             filename = select_npz_console()
             net.load_model(filename)
             results = []
             result,_,_ = net.forward(X1_test,S1_test)
             results.append(result)
         else:
             nets = []
             results = []
             logits = []
             qeffs = []
             for i in range(int(count)):
                 # net = Neural_Physics_Filter(hidden_dim=64)
                 net = Physics_neural_filter()
                 filename = select_npz_console()
                 net.load_model(filename)
                 nets.append(net)
                 result,logit,qeff = net.forward(X1_test,S1_test) # X1_test[:,:,:2]
                 results.append(result)
                 logits.append(logit)
                 qeffs.append(qeff)
         print("\n ======== TEST ========")
         for i in range(5):
             plt.figure(figsize=(10,6))
             print(f"Trajectory {i+1}")
             plt.plot(X1_test[i,:,0], X1_test[i,:,1],'o',alpha=0.5,label="Measurement z(k)")
             plt.plot(Y1_test[i,:,0], Y1_test[i,:,1],'-',linewidth=2,label="True line x(k)")
             for j in range(int(count)):
                 print(f"NET {j+1} x RMSE: {nets[j].loss_fn(results[j],Y1_test,S1_test,logits[j],C1_test,qeffs[j]):2f}")
                 print(f"NET {j+1} y RMSE: {nets[j].loss_fn(results[j],Y1_test,S1_test,logits[j],C1_test,qeffs[j]):2f}")
                 x = results[j][i,:,0].detach().cpu().numpy()
                 y = results[j][i,:,1].detach().cpu().numpy()
                 plt.plot(x, y,'--',linewidth=2,label=f"NET {j+1} estimate")
             plt.xlabel('x')
             plt.ylabel('y')
             plt.legend()
             plt.grid(True)
             plt.show()
