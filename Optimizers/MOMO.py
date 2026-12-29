"""
Implements the MoMo algorithm.

Based on the code of https://github.com/fabian-sp/MoMo/blob/main/momo/momo.py to match our framework.
Authors: Fabian Schaipp, Ruben Ohana, Michael Eickenberg, Aaron Defazio, Robert Gower

"""
import torch

from Optimizers.Optimizer import Optimizer


class MOMO(Optimizer):
    def __init__(self, 
                 params, 

                 lr=1.0,
                 beta=0.9,
                 lb=0):
        
        if lr < 0.0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if (beta < 0.0) or (beta > 1.0):
            raise ValueError("Invalid beta parameter: {}".format(beta))
        
        super().__init__(params)
        
        self.lr = lr
        self.beta = beta
        self.lb = lb

        self.state_layers = [{} for _ in self.params]

    def new_epoch(self):
        super().new_epoch()
        self.state['all_dir_norm'] = []
 
    def step(self, closure):

        loss = closure()
        loss.backward()
                
        ###### Preliminaries
        if self.state['step'] == 0:    
            self.loss_avg = loss.detach().clone()
        
        self.loss_avg = self.beta * self.loss_avg + (1-self.beta) * loss.detach()        

        rho = 1
            
        _dot = 0.
        _gamma = 0.
        _norm = 0.
        
        ############################################################
        # Notation
        # d_k: p.grad_avg, gamma_k: _gamma, \bar f_k: self.loss_avg
      
        for idx_p, p in enumerate(self.params):
            
            grad = p.grad.data.detach()
            state_layer = self.state_layers[idx_p]

            # Initialize EMA
            if self.state['step'] == 0: 
                # Exponential moving average of gradients
                state_layer['grad_avg'] = grad.clone()
                # Exponential moving average of inner product <grad, weight>
                state_layer['grad_dot_w'] = torch.sum(torch.mul(p.data, grad))
                    
            grad_avg, grad_dot_w = state_layer['grad_avg'], state_layer['grad_dot_w']

            grad_avg.mul_(self.beta).add_(grad, alpha=1-self.beta)
            grad_dot_w.mul_(self.beta).add_(torch.sum(torch.mul(p.data, grad)), alpha=1-self.beta)

            _dot += torch.sum(torch.mul(p.data, grad_avg))
            _gamma += grad_dot_w
            _norm += torch.sum(torch.mul(grad_avg, grad_avg))

        
        ### Compute adaptive step size
        t1 = max(self.loss_avg - rho*self.lb + _dot - _gamma, 0.)/_norm
            
        t1 = t1.item() # make scalar
            
        tau = min(self.lr/rho, t1) # step size

        ### Update params
        self.update(tau, loss, self.params, [-self.state_layers[idx_p]['grad_avg'] for idx_p, _ in enumerate(self.params)])

        self.state['step'] += 1
        self.state['all_dir_norm'].append(self.maybe_torch(self.compute_norm([-self.state_layers[idx_p]['grad_avg'] for idx_p, _ in enumerate(self.params)])))
        
        return loss