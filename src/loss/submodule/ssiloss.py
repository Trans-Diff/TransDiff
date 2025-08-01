import torch
import torch.nn as nn
import torch.nn.functional as F

class SSILogLoss(nn.Module):
    def __init__(self, beta=0.15, t_valid=0.0001):
        super(SSILogLoss, self).__init__()
        self.beta = beta
        self.t_valid = t_valid

    def forward(self, pred, gt):
        
        mask = (gt > self.t_valid).type_as(pred).detach()
        pred = pred * mask
        gt = gt * mask

        with torch.cuda.amp.autocast(enabled=False):
            alpha = 1e-7
            g = torch.log(pred + alpha) - torch.log(gt + alpha)
            Dg = torch.var(g[mask]) + self.beta * torch.pow(torch.mean(g[mask]), 2)
            loss = 10 * torch.sqrt(Dg)

        loss = loss.sum()

        return loss