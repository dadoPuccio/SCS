import torch

from Optimizers.SCS import SCS
from Optimizers.ALRMAG import ALRMAG
from Optimizers.MomSPSmax import MomSPSmax
from Optimizers.MOMO import MOMO
from Optimizers.AMMSGD import AMMSGD
from Optimizers.PONOS import PONOS


class OptimizerFactory:

    @staticmethod
    def get_optimizer(opt_dict, params):

        if opt_dict["name"] == 'sgd':
            opt_dict = torch.optim.SGD(params, **{key: value for key, value in opt_dict.items() if key != "name"})

        elif opt_dict["name"] == 'adam':
            opt_dict = torch.optim.Adam(params, **{key: value for key, value in opt_dict.items() if key != "name"})

        elif opt_dict["name"] == 'scs':
            opt_dict = SCS(
                params,
                **{key: value for key, value in opt_dict.items() if key != "name"}
            )
        
        elif opt_dict["name"] == 'alr_mag':
            opt_dict = ALRMAG(
                params,
                **{key: value for key, value in opt_dict.items() if key != "name"},
            )

        elif opt_dict["name"] == 'mom_sps_max':
            opt_dict = MomSPSmax(
                params,
                **{key: value for key, value in opt_dict.items() if key != "name"},
            )

        elif opt_dict["name"] == 'momo':
            opt_dict = MOMO(
                params,
                **{key: value for key, value in opt_dict.items() if key != "name"},
            )

        elif opt_dict["name"] == 'am_msgd':
            opt_dict = AMMSGD(
                params,
                **{key: value for key, value in opt_dict.items() if key != "name"},
            )

        elif opt_dict["name"] == 'ponos':
            opt_dict = PONOS(
                params, 
                **{key: value for key, value in opt_dict.items() if key != "name"},
            )

        else:
            raise ValueError("opt %s does not exist..." % opt_dict["name"])

        return opt_dict
