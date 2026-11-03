# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch


def build_transition_matrix(alpha, beta, device=None):
    """Rows: clean negative/positive; columns: observed negative/positive."""
    if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 1.0):
        raise ValueError('transition probabilities must lie in [0, 1]')
    return torch.tensor([[1. - beta, beta], [alpha, 1. - alpha]],
                        dtype=torch.float32, device=device)


class EpochTransitionEstimator(object):
    """
    Estimate a pair-level similarity transition matrix from epoch statistics.

    Labels follow the Class2Simi-style convention:
        clean 0 = clean negative/dissimilar pair
        clean 1 = clean positive/similar pair
        observed 0 = MoCo negative pair
        observed 1 = MoCo positive pair

    Ts[a, b] = P(observed label b | clean label a):
        [[1 - beta, beta],
         [alpha,    1 - alpha]]
    """
    def __init__(self, threshold=0.5, ema=0.9, eps=1e-6):
        self.threshold = threshold
        self.ema = ema
        self.eps = eps
        self.alpha = None
        self.beta = None
        self.reset_epoch_stats()

    def reset_epoch_stats(self):
        self.pos_low = 0.0
        self.pos_total = 0.0
        self.neg_high = 0.0
        self.neg_total = 0.0
        self.pos_sum = 0.0
        self.neg_sum = 0.0

    @torch.no_grad()
    def update_batch_stats(self, pos_sim, neg_sim):
        pos_sim = pos_sim.detach()
        neg_sim = neg_sim.detach()

        self.pos_low += pos_sim.lt(self.threshold).float().sum().item()
        self.pos_total += pos_sim.numel()
        self.neg_high += neg_sim.ge(self.threshold).float().sum().item()
        self.neg_total += neg_sim.numel()
        self.pos_sum += pos_sim.float().sum().item()
        self.neg_sum += neg_sim.float().sum().item()

    def epoch_stats(self):
        epoch_alpha = self.pos_low / max(self.pos_total, self.eps)
        epoch_beta = self.neg_high / max(self.neg_total, self.eps)
        mean_pos = self.pos_sum / max(self.pos_total, self.eps)
        mean_neg = self.neg_sum / max(self.neg_total, self.eps)
        return {
            'epoch_alpha': epoch_alpha,
            'epoch_beta': epoch_beta,
            'mean_pos_sim': mean_pos,
            'mean_neg_sim': mean_neg,
        }

    def finalize_epoch(self):
        stats = self.epoch_stats()
        epoch_alpha = stats['epoch_alpha']
        epoch_beta = stats['epoch_beta']

        if self.alpha is None or self.beta is None:
            self.alpha = epoch_alpha
            self.beta = epoch_beta
        else:
            self.alpha = self.ema * self.alpha + (1. - self.ema) * epoch_alpha
            self.beta = self.ema * self.beta + (1. - self.ema) * epoch_beta

        stats.update({
            'alpha': self.alpha,
            'beta': self.beta,
        })
        self.reset_epoch_stats()
        return stats

    def has_transition(self):
        return self.alpha is not None and self.beta is not None

    def matrix(self, device=None):
        if not self.has_transition():
            raise RuntimeError('transition matrix is not initialized')
        return build_transition_matrix(self.alpha, self.beta, device=device)

    def state_dict(self):
        return {
            'threshold': self.threshold,
            'ema': self.ema,
            'eps': self.eps,
            'alpha': self.alpha,
            'beta': self.beta,
        }

    def load_state_dict(self, state_dict):
        self.threshold = state_dict['threshold']
        self.ema = state_dict['ema']
        self.eps = state_dict.get('eps', self.eps)
        self.alpha = state_dict['alpha']
        self.beta = state_dict['beta']
        self.reset_epoch_stats()


def transition_corrected_pair_bce_loss(pos_sim, neg_sim, transition_matrix,
                                       lambda_neg=1.0, pair_temperature=1.0,
                                       eps=1e-12):
    """
    Class2Simi-style forward correction for MoCo pair labels.

    The model first predicts clean positive-pair probability p from raw cosine
    similarity, then forward-corrects it through Ts to fit MoCo observed labels.
    """
    if pair_temperature <= 0:
        raise ValueError('pair_temperature must be positive')

    alpha = transition_matrix[1, 0]
    beta = transition_matrix[0, 1]

    p_pos = torch.sigmoid(pos_sim / pair_temperature)
    p_neg = torch.sigmoid(neg_sim / pair_temperature)

    observed_pos_prob = (1. - alpha) * p_pos + beta * (1. - p_pos)
    observed_neg_prob = alpha * p_neg + (1. - beta) * (1. - p_neg)

    loss_pos = -torch.log(observed_pos_prob.clamp(min=eps))
    loss_neg = -torch.log(observed_neg_prob.clamp(min=eps))

    return loss_pos.mean() + lambda_neg * loss_neg.mean()
