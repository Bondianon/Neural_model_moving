import torch
import torch.nn as nn
import numpy as np
from torch.nn import parameter
from torch.optim import optimizer




# ѕараметры данных
NUM_POINTS = [10, 250]       #  оличество точек в одной траектории
NOISE_STD = [0.01, 4]        # (0.01**2, 4**2) —тандартное отклонение шума (насколько "размыты" точки), дисперси€
MEAN = 0.0                   # —мещение шума, математическое ожидание
DATA_RANGE = [-1, 1]         # ƒиапазон, в котором генерируютс€ координаты
IS_NOISE_IN_NN = True
learninggate = 5e-5          # —корость обучени€

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
lam_acc = 0.2                # регул€ци€ ускорени€
lam_phys = 0.15              # регул€ци€ физики
lam_ent = 0.05               # регул€ци€ дл€ энтропии, классификации
lam_del = 0.1                # ограничение  коррел€ции 

def sample_log_uniform(low, high, size):
    return torch.exp(torch.rand(size) * (np.log(high) - np.log(low)) + np.log(low))

def generate_batch(B, dt = 0.5):
    N = torch.randint(NUM_POINTS[0], NUM_POINTS[1]+1, (1,)).item()

    x0 = torch.randn(B,1)
    y0 = torch.randn(B,1)
    vx = torch.randn(B,1) * 0.5
    vy = torch.randn(B,1) * 0.5
    ax = torch.randn(B,1) * 0.05
    ay = torch.randn(B,1) * 0.05

    a_norm = torch.sqrt(ax**2 + ay**2).squeeze()
    clas = torch.zeros(B, dtype=torch.long)
    clas[a_norm > 0.1] = 1
    clas[a_norm > 0.3] = 2

    states = []
    x,y = x0,y0
    for _ in range(N):
        x = x + vx * dt + 0.5 * ax * (dt**2)
        y = y + vy * dt + 0.5 * ay * (dt**2)
        vx = vx + ax * dt
        vy = vy + ay * dt
        states.append(torch.stack([x,y],dim=2))

    true_traj =  torch.cat(states,dim=1)
    sigma = sample_log_uniform(NOISE_STD[0], NOISE_STD[1], (B, N, 2))
    noise = torch.randn_like(true_traj) * sigma

    z = true_traj + noise
    t_norm = torch.linspace(0,1,N).view(1,N,1).repeat(B,1,1)

    inp = torch.cat([z,torch.log(sigma),t_norm],dim=2)
    return inp.to(DEVICE), true_traj.to(DEVICE), sigma.to(DEVICE), clas.to(DEVICE)

def physics_step(state,
                 dt: float = 0.5):
    x,y,vx,vy,ax,ay = state.split(1,dim=1)

    x = x + vx * dt + 0.5 * ax * (dt**2)
    y = y + vy * dt + 0.5 * ay * (dt**2)
    vx = vx + ax * dt
    vy = vy + ay * dt

    return torch.cat([x,y,vx,vy,ax,ay],dim=1)

class CorrectionLSTM(nn.Module):
    def __init__(self,
                 hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=5,
                            hidden_size=hidden,
                            batch_first=True)
        self.classifier = nn.Linear(hidden,3)
        self.Q = nn.Parameter(torch.eye(6).unsqueeze(0).repeat(3,1,1))
        self.fc = nn.Linear(hidden,
                            6)
        pass
    def forward(self,
                x:torch.Tensor):
        out,_ = self.lstm(x)
        logits = self.classifier(out[:,-1])
        p = torch.softmax(logits,dim=1)
        Qeff = (p[:,:,None,None] * self.Q).sum(dim=1)
        return self.fc(out), logits, Qeff
    pass

class Physics_neural_filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.corrector = CorrectionLSTM()
        self.s0 = nn.Parameter(torch.zeros(6))
        self.optimizer = torch.optim.Adam(self.parameters(), lr = learninggate)
        pass

    def forward(self,
                inp: torch.Tensor,
                sigma: torch.Tensor):
        B,N,_ = inp.shape
        delta, logits, Qeff = self.corrector(inp)
        state = self.s0.unsqueeze(0).repeat(B,1)
        states = []

        for n in range(N):
            state_pred = physics_step(state)
            scale = sigma[:,n].mean(dim=1,keepdim=True)
            corr = delta[:,n] * torch.tanh(scale)

            state = state_pred + corr
            states.append(state.unsqueeze(1))
        
        return torch.cat(states,dim=1), logits, Qeff

    def loss_fn(self,
                states: torch.Tensor,
                target: torch.Tensor,
                sigma: torch.Tensor,
                logits: torch.Tensor,
                clas: torch.Tensor,
                Qeff: torch.Tensor):
        pos = states[:,:,:2]
        acc = states[:,:,4:6]

        '''
        err = (pos - target)**2
        weighted = err / (sigma**2 + 1e-8)
        mse = weighted.mean()

        acc_scale = acc.detach().std() + 1e-8
        smooth = (acc / acc_scale).pow(2).mean()

        pred = physics_step(states[:,1:].reshape(-1,6))
        res = states[:,1:].reshape(-1,6) - pred
        Qeff = Qeff / torch.trace(Qeff).detach()
        Qinv = torch.linalg.inv(Qeff).repeat_interleave(res.shape[0]//Qeff.shape[0],0)
        phys = (res.unsqueeze(1) @ Qinv @ res.unsqueeze(2)).mean() / res.shape[1]

        l_clas = nn.CrossEntropyLoss()(logits,clas)
        ent = -(torch.softmax(logits,1) * torch.log_softmax(logits,1)).sum(1).mean()
        ent = ent / torch.log(torch.tensor(logits.shape[1], device=logits.device))
        '''
        err = (pos - target)**2
        meas = (err / (sigma**2 + 1e-8)).mean()

        acc_scale = acc.detach().std() + 1e-8
        smooth = (acc / acc_scale).pow(2).mean()

        pred = physics_step(states[:,:-1].reshape(-1,6))
        res = states[:,1:].reshape(-1,6) - pred
        Qeff = Qeff / ((Qeff.diagonal(dim1=1,dim2=2).sum(dim=1)).view(-1,1,1) + 1e-8)
        Qinv = torch.linalg.inv(Qeff).repeat_interleave(res.shape[0]//Qeff.shape[0],0)
        phys = (res.unsqueeze(1) @ Qinv @ res.unsqueeze(2)).mean() / res.shape[1]

        l_clas = nn.CrossEntropyLoss()(logits,clas)
        ent = -(torch.softmax(logits,dim=1) * torch.log(torch.softmax(logits,dim=1) + 1e-8)).sum(1).mean()
        ent = ent / np.log(torch.softmax(logits,dim=1).shape[1])

        return meas + lam_acc*smooth + lam_phys*phys + l_clas + lam_ent*ent

    def train(self,
              inp: torch.Tensor,
              sigma: torch.Tensor,
              target: torch.Tensor,
              clas: torch.Tensor):
        self.optimizer.zero_grad()
        states, logits, Qeff = self.forward(inp, sigma)
        loss = self.loss_fn(states, target, sigma, logits, clas, Qeff)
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
        state_dict = torch.load(filename, map_location = DEVICE)
        self.load_state_dict(state_dict)
        print(f"[OK] Net has been loaded: {filename}")
        pass

    pass




