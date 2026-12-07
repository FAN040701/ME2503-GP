import numpy as np
import torch

def metrics(pred,y):
    classes=[float((pred[y==c]==c).mean()) for c in range(30)]
    return {'accuracy':float((pred==y).mean()),'macro_accuracy':float(np.mean(classes)),
            'class_accuracy':classes,'instances':len(y)}


def macro_accuracy(pred,y):
    return float(torch.stack([(pred[y==c]==c).float().mean() for c in range(30) if (y==c).any()]).mean())
