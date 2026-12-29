import torch


class SoftmaxLoss:

    def __init__(self):
        self.criterion = torch.nn.CrossEntropyLoss(reduction="mean")

    def __call__(self, model, images, labels):
        if torch.is_grad_enabled():
            model.train()
        else:
            model.eval()

        logits = model(images)
        loss = self.criterion(logits, labels.view(-1))

        return loss
