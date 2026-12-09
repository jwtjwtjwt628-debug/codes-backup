import torch
from torch import nn
import numpy as np


def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
    return float(2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter)) - (high - low) + low)


def grl_hook(coeff):
    def fun1(grad):
        return -coeff * grad.clone()
    return fun1


class SingleDomainDiscriminator(nn.Module):
    def __init__(self, in_feature, hidden_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_feature, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class GlobalDomainDiscriminator(nn.Module):
    def __init__(self, in_feature, hidden_size, max_iter=10000.0,
                 trade_off='Step', lam=1.0):
        super().__init__()
        self.ad_layer1 = nn.Sequential(
            nn.Linear(in_feature, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(),
        )
        self.ad_layer2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(),
        )
        self.ad_layer3 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = max_iter
        self.trade_off = trade_off
        self.lam = lam

    def forward(self, x):
        if self.training:
            self.iter_num += 1
        if self.trade_off == 'Cons':
            coeff = self.lam
        else:
            coeff = calc_coeff(self.iter_num, self.high, self.low, self.alpha, self.max_iter)
        x = x * 1.0
        if x.requires_grad:
            x.register_hook(grl_hook(coeff))
        x = self.ad_layer1(x)
        x = self.ad_layer2(x)
        y = self.ad_layer3(x)
        y = self.sigmoid(y)
        return y


class FineGrainedAdversarialNet(nn.Module):
    def __init__(self, in_feature, hidden_size, num_classes, max_iter=10000.0,
                 trade_off='Step', lam=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.max_iter = max_iter
        self.trade_off = trade_off
        self.lam = lam
        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0

        self.discriminators = nn.ModuleList([
            SingleDomainDiscriminator(in_feature, hidden_size)
            for _ in range(num_classes)
        ])

    def forward(self, features, class_weights):
        """
        features: (B, D) - feature vectors after GRL
        class_weights: (B, K) - soft class assignment weights (entropy-modulated)
        Returns: (B, K) - per-class domain predictions
        """
        if self.training:
            self.iter_num += 1

        if self.trade_off == 'Cons':
            coeff = self.lam
        else:
            coeff = calc_coeff(self.iter_num, self.high, self.low, self.alpha, self.max_iter)

        features = features * 1.0
        if features.requires_grad:
            features.register_hook(grl_hook(coeff))

        outputs = []
        for k in range(self.num_classes):
            out_k = self.discriminators[k](features).squeeze(-1)  # (B,)
            outputs.append(out_k)
        return torch.stack(outputs, dim=1)  # (B, K)

    def get_loss(self, domain_preds, domain_labels, class_weights, entropy_weights):
        """
        domain_preds: (B, K) - per-class domain predictions
        domain_labels: (B,) - 1 for source, 0 for target
        class_weights: (B, K) - soft class assignment (from classifier softmax)
        entropy_weights: (B,) - per-sample entropy-based weight
        """
        bce = nn.BCELoss(reduction='none')
        loss = 0.0
        for k in range(self.num_classes):
            pred_k = domain_preds[:, k]
            loss_k = bce(pred_k, domain_labels)  # (B,)
            weighted_loss_k = loss_k * class_weights[:, k] * entropy_weights
            loss += weighted_loss_k.sum()
        total_weight = (class_weights * entropy_weights.unsqueeze(1)).sum() + 1e-8
        return loss / total_weight
