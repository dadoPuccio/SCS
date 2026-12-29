import copy
import torch

from Optimizers.LineSearchOptimizer import LineSearchOptimizer


class SCS(LineSearchOptimizer):

    def __init__(self,
                 params,

                 # Line search parameters
                 c=0.5,
                 delta=0.5,
                 nmt_max_window=400,
                 nmt_dec_factor=10,
                 max_lk=5,

                 # Polyak step-size parameters
                 c_p = 1, 
                 f_star = 0,
                 eps = 1e-8,
                 max_eta = 1e6,
                 min_eta = 1e-6,

                 # constant 
                 alpha_m = 0.1,
                 beta_m = 0.9,

                 # alr_mag and mom_sps_max
                 c_p_d2 = 1,
                 max_eta_d2 = 1e6,
                 min_eta_d2 = 1e-6,

                 # momo
                 lr = 1,

                 # ammsgd
                 eta = 0.1,
                 lam = 0.1,
                 
                 g_fact = 'polyak', 
                 d2_mode = 'alr_mag'
                 ):
        
        assert None not in [c_p, f_star, max_eta, min_eta, c_p_d2, alpha_m, beta_m, g_fact, eps]
        assert d2_mode in ['constant', 'alr_mag', 'mom_sps_max', 'momo', 'ammsgd']

        super().__init__(params, c=c, delta=delta, zhang_xi=1, max_lk=max_lk)

        self.nmt_max_window = nmt_max_window
        self.nmt_dec_factor = nmt_dec_factor

        self.c_p = c_p
        self.f_star = f_star
        self.eps = eps
        self.max_eta = max_eta
        self.min_eta = min_eta
        
        # constant
        self.alpha_m = alpha_m
        self.beta_m = beta_m

        # alr_mag and mom_sps_max
        self.c_p_d2 = c_p_d2
        self.max_eta_d2 = max_eta_d2
        self.min_eta_d2 = min_eta_d2

        # momo
        self.lr = lr

        # ammsgd
        self.eta = eta
        self.lam = lam

        self.g_fact = g_fact
        self.d2_mode = d2_mode

        self.nmt_window = []
        
        if d2_mode in ['constant', 'alr_mag']:
            self.mag = [torch.zeros_like(p) for p in self.params]
        elif d2_mode == 'momo':
            self.state_layers = [{} for _ in self.params]
        elif d2_mode == 'ammsgd':
            self.direction = [torch.zeros_like(p) for p in self.params]

        self.old_params = [copy.deepcopy(p) for p in self.params] 

    def new_epoch(self):
        super().new_epoch()
        self.state['all_grad_norm'] = []
        self.state['all_suff_decr'] = []
        self.state['all_g_fact'] = []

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

        # Compute P2 direction
        if self.d2_mode == "constant":
            self.mag = [self.beta_m * p_mag + p.grad for p, p_mag in zip(self.params, self.mag)]
            direction = [- self.alpha_m * g for g in self.mag]

        elif self.d2_mode == 'alr_mag':
            self.mag = [self.beta_m * p_mag + p.grad for p, p_mag in zip(self.params, self.mag)]
            direction = [-g for g in self.mag]
            dir_norm = self.compute_norm(direction)

            eta = max(min((loss.item() - self.f_star) / (self.c_p_d2 * dir_norm ** 2 + self.eps), self.max_eta_d2), self.min_eta_d2)
            direction = [eta * d for d in direction]

        elif self.d2_mode == "mom_sps_max":
            eta = max((1 - self.beta_m) * min((loss.item() - self.f_star) / (self.c_p_d2 * grad_norm ** 2 + self.eps), self.max_eta_d2), self.min_eta_d2)
            direction = [- eta * g + self.beta_m * (p - p_old) for g, p, p_old in zip(grad_current, params_current, self.old_params)]

        elif self.d2_mode == "momo": 
            
            if self.state['step'] == 0:    
                self.loss_avg = loss.detach().clone()
        
            self.loss_avg = self.beta_m * self.loss_avg + (1-self.beta_m) * loss.detach()        
                
            _dot = 0.
            _gamma = 0.
            _norm = 0.
        
            for idx_p, p in enumerate(self.params):
                
                grad = p.grad.data.detach()
                state_layer = self.state_layers[idx_p]

                if self.state['step'] == 0: 
                    state_layer['grad_avg'] = grad.clone()
                    state_layer['grad_dot_w'] = torch.sum(torch.mul(p.data, grad))
                        
                grad_avg, grad_dot_w = state_layer['grad_avg'], state_layer['grad_dot_w']

                grad_avg.mul_(self.beta_m).add_(grad, alpha=1-self.beta_m)
                grad_dot_w.mul_(self.beta_m).add_(torch.sum(torch.mul(p.data, grad)), alpha=1-self.beta_m)

                _dot += torch.sum(torch.mul(p.data, grad_avg))
                _gamma += grad_dot_w
                _norm += torch.sum(torch.mul(grad_avg, grad_avg))

            t1 = max(self.loss_avg - self.f_star + _dot - _gamma, 0.)/_norm
                
            t1 = t1.item()
                
            tau = min(self.lr, t1)

            direction = [-tau * self.state_layers[idx_p]['grad_avg'] for idx_p, _ in enumerate(self.params)]

        elif self.d2_mode == "ammsgd":

            if self.state['step'] == 0:
                self.direction = [g for g in grad_current]
            else:
                grad_norm_2 = grad_norm ** 2
                dir_norm_2 = 0.
                gTd = 0.
                for g, d in zip(grad_current, self.direction): 
                    dir_norm_2 += torch.sum(torch.mul(d, d))
                    gTd += torch.sum(torch.mul(g, d))

                beta = min( max((grad_norm_2 - self.lam * dir_norm_2 + 2 * self.lam * gTd) / (grad_norm_2 + dir_norm_2 - 2 * gTd), 0), self.beta_m)
                self.direction = [(beta + self.lam) / (1 + self.lam) * d + (1 - beta) / (1 + self.lam) * g for g, d in zip(grad_current, self.direction)]

            direction = [-self.eta * d for d in self.direction]

        if self.g_fact == "polyak":
            g_fact = max(min((loss.item() - self.f_star) / (self.c_p * grad_norm ** 2 + self.eps), self.max_eta), self.min_eta)
        else:
            g_fact = self.g_fact

        self.state['all_g_fact'].append(self.maybe_torch(g_fact))

        suff_dec = g_fact * suff_dec

        P0 = params_current
        P1 = [p - g_fact / 2 * g for p, g in zip(params_current, grad_current)]
        P2 = [p + d for p, d in zip(params_current, direction)]
    
        self.update(1, loss, P0, P1, P2, suff_dec, closure)
    
        self.old_params = [copy.deepcopy(p) for p in params_current]

        self.state['step'] += 1
        self.state['all_grad_norm'].append(self.maybe_torch(grad_norm))
        self.state['all_suff_decr'].append(self.maybe_torch(suff_dec))
        
        return loss

    @torch.no_grad()
    def update(self, 
               step_size: torch.tensor, loss: torch.tensor, 
               P0: list, P1: list, P2: list, 
               suff_dec: torch.tensor, closure_deterministic):
        
        assert suff_dec > -1e-8

        if len(self.nmt_window) >= max(min(int(self.state['step'] / self.nmt_dec_factor), self.nmt_max_window), 1):
            self.nmt_window.pop(0)
        self.nmt_window.append(loss.item())

        self.C_k = max(self.nmt_window)
        
        if loss.item() > 1e-12:
            
            found = False

            for e in range(10):

                # try a prospective step
                self.try_update(self.params, step_size, P0, P1, P2)

                # compute the loss at the next step; no need to compute gradients.
                loss_next = closure_deterministic()
                self.state['n_forwards'] += 1

                found, step_size = self.check_armijo_conditions(step_size=step_size,
                                                                loss=self.C_k,
                                                                suff_dec=suff_dec,
                                                                loss_next=loss_next,
                                                                c=self.c,
                                                                beta_b=self.delta)

                if found:
                    break

            if not found:
                step_size = torch.tensor(data=1e-6)
                self.try_update(self.params, step_size, P0, P1, P2)

            self.state['backtracks'] += e
            self.lk = min(max(self.lk + e - 1, 0), self.max_lk)

        else: 
            step_size = torch.tensor(0.)
            loss_next = torch.tensor(loss.item())

        self.state['all_step'].append(self.maybe_torch(step_size))
        self.state['all_loss'].append(self.maybe_torch(loss))
        self.state['all_dec'].append(max(self.maybe_torch(loss) - self.maybe_torch(loss_next), 0))

    @torch.no_grad()
    def try_update(self, params, step_size, P0, P1, P2):
        for p_next, p0, p1, p2 in zip(params, P0, P1, P2):
            p_next.data = (1 - step_size) ** 2 * p0 + 2 * (1 - step_size) * step_size * p1 + step_size ** 2 * p2
