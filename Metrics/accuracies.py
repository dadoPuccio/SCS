class SoftmaxAccuracy:
    def __call__(self, model, images, labels):
        logits = model(images)
        pred_labels = logits.argmax(dim=1)
        acc = (pred_labels == labels).float().mean()
        return acc
