import torch


class Cnn(torch.nn.Module):

    def __init__(self, input_channels=1, n_classes=10, activation="relu", n_conv_filters=32, fc_size=512):

        assert activation in ["relu", "sigmoid", "elu", "silu"]

        super().__init__()

        self.weights = torch.nn.ParameterList()

        # CNN 1
        w1 = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n_conv_filters, input_channels, 5, 5))))
        b1 = torch.nn.Parameter(torch.zeros((n_conv_filters)))

        self.weights.append(w1)
        self.weights.append(b1)

        # CNN 2
        w2 = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n_conv_filters, n_conv_filters, 5, 5))))
        b2 = torch.nn.Parameter(torch.zeros(n_conv_filters))

        self.weights.append(w2)
        self.weights.append(b2)

        # CNN 3
        w3 = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros((n_conv_filters, n_conv_filters, 5, 5))))
        b3 = torch.nn.Parameter(torch.zeros(n_conv_filters))

        self.weights.append(w3)
        self.weights.append(b3)

        # FC
        w4 = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros(fc_size, n_conv_filters * 36)))
        b4 = torch.nn.Parameter(torch.zeros(fc_size))
        
        self.weights.append(w4)
        self.weights.append(b4)

        # Linear
        w5 = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.zeros(n_classes, fc_size)))
        b5 = torch.nn.Parameter(torch.zeros(1, n_classes))

        self.weights.append(w5)
        self.weights.append(b5)

        if activation == "relu":
            self.activation = torch.nn.functional.relu
            
        elif activation == "elu":
            self.activation = torch.nn.functional.elu
            
        elif activation == "silu":
            self.activation = torch.nn.functional.silu

        elif activation == "sigmoid":
            self.activation = torch.nn.functional.sigmoid        

    def forward(self, x, weights=None):

        if weights is None:
            weights = self.weights
        
        # CNN 1
        x = torch.nn.functional.conv2d(x, weights[0], weights[1], stride=1)
        x = self.activation(x)

        # CNN 2
        x = torch.nn.functional.conv2d(x, weights[2], weights[3], stride=2)
        x = self.activation(x)

        # CNN 3
        x = torch.nn.functional.conv2d(x, weights[4], weights[5], stride=1)
        x = self.activation(x)

        x = torch.flatten(x, start_dim=1)

        # FC
        x = torch.nn.functional.linear(x, weights[6], weights[7])
        x = self.activation(x)

        # Linear
        x = torch.nn.functional.linear(x, weights[8], weights[9])

        return x
    
    def n_params(self):
        return sum(p.numel() for p in self.parameters())