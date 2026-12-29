import copy

from Optimizers.LineSearchOptimizer import LineSearchOptimizer


class PONOS(LineSearchOptimizer):

    def __init__(self,
                 params,

                 c=0.5,
                 delta=0.5,
                 zhang_xi=1,
                 max_lk=5,

                 # Polyak step-size
                 c_p = 1,
                 f_star = 0,
                 eps = 1e-8,
                 max_eta = 1e6,
                 min_eta = 1e-6,
                 
                 ):
        
        assert None not in [c_p, f_star, max_eta, min_eta, eps]

        super().__init__(params, c=c, delta=delta, zhang_xi=zhang_xi, max_lk=max_lk)

        self.c_p = c_p
        self.f_star = f_star
        self.eps = eps
        self.max_eta = max_eta
        self.min_eta = min_eta

    def new_epoch(self):
        super().new_epoch()
        self.state['all_grad_norm'] = []
        self.state['all_suff_decr'] = []

    def step(self, closure):

        # get loss and compute gradients
        loss = closure()
        loss.backward()

        self.state['n_forwards'] += 1
        self.state['n_backwards'] += 1

        # save the current parameters:
        params_current = copy.deepcopy(self.params)
        grad_current = self.get_grad_list(self.params)

        grad_norm = self.compute_norm(grad_current)
        suff_dec = grad_norm ** 2

        direction = [-g for g in grad_current]

        step_size =  max(min((loss.item() - self.f_star) / (self.c_p * grad_norm ** 2 + self.eps) * self.delta**self.lk, self.max_eta), self.min_eta)
    
        self.update(step_size, loss, params_current, direction, suff_dec, closure)
    
        self.state['step'] += 1
        self.state['all_grad_norm'].append(self.maybe_torch(grad_norm))
        self.state['all_suff_decr'].append(self.maybe_torch(suff_dec))
        self.state['old_step_size'] = self.state['all_step'][-1]
        
        return loss
