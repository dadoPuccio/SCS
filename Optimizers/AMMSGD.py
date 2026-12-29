import torch

from Optimizers.Optimizer import Optimizer


class AMMSGD(Optimizer):

    def __init__(self,
                 params,
                
                 # Momentum params
                 eta = 0.1, # lr in the paper
                 lam = 0.1,
                 beta_max = 0.9              
                 ):
        
        assert None not in [eta, lam, beta_max]

        super().__init__(params)

        self.eta = eta
        self.lam = lam
        self.beta_max = beta_max     
        
        self.direction = [torch.zeros_like(p) for p in self.params]

    def new_epoch(self):
        super().new_epoch()
        self.state['all_beta'] = []
        self.state['all_grad_norm_2'] = []
        self.state['all_dir_norm_2'] = []
        self.state['all_gTd'] = []

    def step(self, closure):
       
        # get loss and compute gradients
        loss = closure()
        loss.backward()

        grad_current = self.get_grad_list(self.params)

        grad_norm_2 = 0.
        dir_norm_2 = 0.
        gTd = 0.

        if self.state['step'] == 0:
            beta = 0
            self.direction = [-g for g in grad_current]

        else:
            for g, d in zip(grad_current, self.direction): 
                grad_norm_2 += torch.sum(torch.mul(g, g))
                dir_norm_2 += torch.sum(torch.mul(-d, -d))
                gTd += torch.sum(torch.mul(g, -d))

            beta = min( max((grad_norm_2 - self.lam * dir_norm_2 + 2 * self.lam * gTd) / (grad_norm_2 + dir_norm_2 - 2 * gTd), 0), self.beta_max)

            self.direction = [(beta + self.lam) / (1 + self.lam) * d - (1 - beta) / (1 + self.lam) * g for g, d in zip(grad_current, self.direction)]

        self.update(self.eta, loss, self.params, self.direction)

        self.state['step'] += 1
        self.state['all_beta'].append(self.maybe_torch(beta))
        self.state['all_grad_norm_2'].append(self.maybe_torch(grad_norm_2))
        self.state['all_dir_norm_2'].append(self.maybe_torch(dir_norm_2))
        self.state['all_gTd'].append(self.maybe_torch(gTd))
        
        return loss
