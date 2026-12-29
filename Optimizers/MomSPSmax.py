import copy 

from Optimizers.Optimizer import Optimizer

class MomSPSmax(Optimizer):

    def __init__(self,
                 params,

                 # Polyak step-size params
                 c_p = 1,
                 f_star = 0.,
                 eps = 1e-8,
                 max_eta = 1e6,
                 min_eta = 1e-6,
                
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
        self.beta = beta     
        
        self.old_params = [copy.deepcopy(p) for p in self.params] 

    def new_epoch(self):
        super().new_epoch()
        self.state['all_grad_norm'] = []

    def step(self, closure):
       
        # get loss and compute gradients
        loss = closure()
        loss.backward()

        params_current = copy.deepcopy(self.params)
        grad_current = self.get_grad_list(self.params)

        grad_norm = self.compute_norm(grad_current)

        eta = max((1 - self.beta) * min((loss.item() - self.f_star) / (self.c_p * grad_norm ** 2 + self.eps), self.max_eta), self.min_eta)
        direction = [- eta * g + self.beta * (p - p_old) for g, p, p_old in zip(grad_current, params_current, self.old_params)]

        self.update(1, loss, params_current, direction)

        self.old_params = [copy.deepcopy(p) for p in params_current]

        self.state['step'] += 1
        self.state['all_grad_norm'].append(self.maybe_torch(grad_norm))
        
        return loss
