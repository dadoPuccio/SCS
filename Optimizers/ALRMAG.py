import torch

from Optimizers.Optimizer import Optimizer


class ALRMAG(Optimizer):

    def __init__(self,
                 params,

                 # Polyak step-size params
                 c_p = 1,
                 f_star = 0.,
                 eps = 1e-8,
                 max_eta = 1e6,
                 min_eta = 1e-6,
                 max_eta_warmup=0.1,
                
                 # Momentum params
                 beta = 0.9              
                 ):
        
        assert None not in [c_p, f_star, eps, max_eta, min_eta, beta]

        super().__init__(params)

        self.c_p = c_p
        self.f_star = f_star
        self.eps = eps
        self.max_eta = max_eta
        self.min_eta = min_eta
        self.max_eta_warmup = max_eta_warmup
        self.beta = beta     
        
        self.mag = [torch.zeros_like(p) for p in self.params]

    def new_epoch(self):
        super().new_epoch()
        self.state['all_dir_norm'] = []

    def step(self, closure):
       
        # get loss and compute gradients
        loss = closure()
        loss.backward()

        self.mag = [self.beta * p_mag + p.grad for p, p_mag in zip(self.params, self.mag)]
        direction = [-g for g in self.mag]

        # Polyak step-size
        dir_norm = self.compute_norm(direction)

        if self.max_eta == "warmup":
            max_eta = min(1e-4 * (self.state['step']+1), self.max_eta_warmup)
        else:
            max_eta = self.max_eta

        step_size = max(min((loss.item() - self.f_star) / (self.c_p * dir_norm ** 2 + self.eps), max_eta), self.min_eta)

        self.update(step_size, loss, self.params, direction)

        self.state['step'] += 1
        self.state['all_dir_norm'].append(self.maybe_torch(dir_norm))
        
        return loss
