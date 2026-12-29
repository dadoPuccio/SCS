import math
from torchvision.models.vision_transformer import vit_b_32, vit_b_16

from Models.base_networks.mlp import Mlp   
from Models.base_networks.cnn import Cnn
from Models.base_networks.res_net.res_net import ResNet
from Models.base_networks.res_net.no_batch_norm.res_net_nbn import ResNetNBN


class ModelFactory:
    
    @staticmethod
    def get_model(model_name, input_shape, output_size):

        print("Input shape", input_shape, "\t Output shape", output_size)

        if model_name == "mlp":
            model = Mlp(input_size=math.prod(input_shape), n_classes=output_size)
        
        elif model_name == "cnn":
            model = Cnn(input_channels=input_shape[0], n_classes=output_size)

        elif model_name == "resnet34":
            model = ResNet([3, 4, 6, 3], num_classes=output_size)

        elif model_name == "resnet18_bn":
            model = ResNetNBN([2, 2, 2, 2], num_classes=output_size, conf_params={"c": 2.0, "init": [0, 1, 2, 3]}, fan="fan_out")

        elif model_name == "vit_b_32":
            model = vit_b_32(image_size=input_shape[1], num_classes=output_size)

        elif model_name == "vit_b_16":
            model = vit_b_16(image_size=input_shape[1], num_classes=output_size)
            
        return model
