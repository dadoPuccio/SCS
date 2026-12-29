import torch

from Optimizers.Optimizer import Optimizer


class LineSearchOptimizer(Optimizer):
    
    def __init__(self,
                 params,
                         
                 # Line Search parameters
                 c=0.5, 
                 delta=0.5,
                 zhang_xi=1,
                 max_lk=5
                 ):
        
        assert None not in [c, delta, zhang_xi, max_lk]

        super().__init__(params)

        # Line Search parameters
        self.c = c
        self.delta = delta
        self.zhang_xi = zhang_xi

        self.lk = 0
        self.max_lk = max_lk

        self.Q_k = 0
        self.C_k = 0
        
        # Stats
        self.state['n_forwards'] = 0
        self.state['n_backwards'] = 0


    def new_epoch(self):
        super().new_epoch()
        self.state['all_dec'] = []
        self.state['backtracks'] = 0
        
    @torch.no_grad()
    def update(self,
               step_size: torch.tensor, loss: torch.tensor, 
               params_current: list, direction: list, 
               suff_dec: torch.tensor, closure_deterministic):
        
        assert suff_dec > 0

        # compute nonmonotone terms for the Zhang&Hager line search
        q_kplus1 = self.zhang_xi * self.Q_k + 1
        self.C_k = (self.zhang_xi * self.Q_k * self.C_k + loss.item()) / q_kplus1
        self.Q_k = q_kplus1
        self.C_k = max(self.C_k, loss.item())
        
        if loss.item() > 1e-8:
            
            found = False

            for e in range(10):
                
                # try a prospective step
                self.try_update(self.params, step_size, params_current, direction)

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
                self.try_update(self.params, step_size, params_current, direction)

            self.state['backtracks'] += e
            self.lk = min(max(self.lk + e - 1, 0), self.max_lk) # tenuto per evenienza

        else: 
            step_size = torch.tensor(0.)
            loss_next = torch.tensor(loss.item())

        self.state['all_step'].append(self.maybe_torch(step_size))
        self.state['all_loss'].append(self.maybe_torch(loss))
        self.state['all_dec'].append(max(self.maybe_torch(loss) - self.maybe_torch(loss_next), 0)) 

    # Armijo line search
    @torch.no_grad()
    def check_armijo_conditions(self, step_size, loss, suff_dec,
                                loss_next, c, beta_b):
        found = False
        sufficient_decrease = step_size * c * suff_dec
        rhs = loss - sufficient_decrease
        break_condition = loss_next - rhs
        if (break_condition <= 0):
            found = True
        else:
            step_size = step_size * beta_b

        return found, step_size
