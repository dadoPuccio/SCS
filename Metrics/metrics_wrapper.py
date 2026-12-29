import torch

from Metrics.losses import SoftmaxLoss
from Metrics.accuracies import SoftmaxAccuracy


class MetricsWrapper:
    
    @staticmethod
    def get_metric_function(metric_name):

        if metric_name == "softmax_loss":
            return SoftmaxLoss()
        
        elif metric_name == "softmax_accuracy":
            return SoftmaxAccuracy()

    @torch.no_grad()
    def compute_metric_on_dataset(model, data_loader, metric_names, device):

        functions = {}
        scores = {}

        for metric_name in metric_names:
            functions[metric_name] = MetricsWrapper.get_metric_function(metric_name)
            scores[metric_name] = 0.
        
        model.eval()

        for images, labels, _ in data_loader:
            images, labels = images.to(device), labels.to(device)

            for metric_name in metric_names:
                scores[metric_name] += functions[metric_name](model, images, labels).item() * images.shape[0] 
        
        for metric_name in metric_names:
            scores[metric_name] = float(scores[metric_name] / len(data_loader.dataset))

        return scores
