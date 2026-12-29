import torch
from abc import abstractmethod


class Optimizer(torch.optim.Optimizer):
    
    def __init__(self,
                 params):

        params = list(params)
        super().__init__(params, {})

        self.params = params 
        
        self.state['step'] = 0

    def new_epoch(self):
        self.state['all_step'] = []
        self.state['all_loss'] = []

    @abstractmethod
    def step(self, closure):    
        raise NotImplementedError("DERIVED CLASS SHOULD IMPLEMENT step() METHOD")

    @torch.no_grad()
    def update(self, step_size: torch.tensor, loss: torch.tensor,
                     params_current: list, direction: list):
        
        self.try_update(self.params, step_size, params_current, direction)

        self.state['all_step'].append(self.maybe_torch(step_size))
        self.state['all_loss'].append(self.maybe_torch(loss))

    @torch.no_grad()
    def try_update(self, params, step_size, params_current, direction):
        for p_next, p_current, d in zip(params, params_current, direction):
            p_next.data = p_current + step_size * d 
        
    @torch.no_grad()
    def compute_norm(self, direction):
        res = 0.
        for d in direction: 
            res += torch.sum(torch.mul(d, d)) # linearized Scalar products
        return torch.sqrt(res)
    
    @torch.no_grad()
    def compute_scalar_product(self, direction_1, direction_2):
        res = 0.
        for d_1, d_2 in zip(direction_1, direction_2): 
            res += torch.sum(torch.mul(d_1, d_2)) # linearized Scalar products
        return res
    
    @torch.no_grad()
    def get_grad_list(self, params):
        return [p.grad for p in params]

    @staticmethod
    def maybe_torch(value):
        if isinstance(value, torch.Tensor):
            return value.item()
        else:
            return value
