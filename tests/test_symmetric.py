"""CPU regression checks for one-way and symmetric MoCo projections."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from moco.builder import MoCo
from moco.cosine_infonce import cosine_infonce_loss


class TinyEncoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(3, num_classes)

    def forward(self, x):
        return self.fc(x)


@unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
class SymmetricTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dist.init_process_group("gloo", init_method=Path(tmp.name, "store").as_uri(),
                                rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        self.a = torch.tensor([[1., .2, .5], [.3, .7, .8]], requires_grad=True)
        self.b = torch.tensor([[.4, .8, .3], [.9, .5, .2]], requires_grad=True)

    def test_symmetric_mlp(self):
        model = MoCo(TinyEncoder, dim=3, K=8, m=.5, T=.2, mlp=True, symmetric=True)
        for encoder in (model.encoder_q, model.encoder_k):
            self.assertEqual(list(map(type, encoder.fc)), [nn.Linear, nn.ReLU, nn.Linear])
            for layer in (encoder.fc[0], encoder.fc[2]):
                nn.init.eye_(layer.weight)
                nn.init.zeros_(layer.bias)
        # One EMA step should move the key bias from zero to exactly .1.
        nn.init.constant_(model.encoder_q.fc[2].bias, .2)
        old_queue = model.queue.clone()
        with patch.object(model, "_dequeue_and_enqueue", wraps=model._dequeue_and_enqueue) as enqueue:
            logits, targets, (pos, neg) = model(self.a, self.b, return_cosines=True)
            enqueue.assert_called_once()

        torch.testing.assert_close(model.encoder_k.fc[2].bias, torch.full((3,), .1))
        q = F.normalize(torch.cat([self.a, self.b]) + .2, dim=1)
        k = F.normalize(torch.cat([self.b, self.a]) + .1, dim=1)
        torch.testing.assert_close(pos, (q * k).sum(dim=1, keepdim=True))
        torch.testing.assert_close(neg, q @ old_queue)
        torch.testing.assert_close(logits, torch.cat([pos, neg], dim=1) / .2)
        torch.testing.assert_close(targets, torch.zeros(4, dtype=torch.long))
        torch.testing.assert_close(model.queue[:, :4], k.T)
        torch.testing.assert_close(model.queue[:, 4:], old_queue[:, 4:])
        self.assertEqual(model.queue_ptr.item(), 4)

        cosine_infonce_loss(logits, targets, (pos, neg)).backward()
        for tensor in (self.a, self.b, model.encoder_q.fc[0].weight, model.encoder_q.fc[2].weight):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for p in model.encoder_k.parameters()))

    def test_default_one_way(self):
        model = MoCo(TinyEncoder, dim=3, K=8)
        self.assertIsInstance(model.encoder_q.fc, nn.Linear)
        logits, target = model(self.a, self.b)
        self.assertEqual(logits.shape, (2, 9))
        self.assertEqual(model.queue_ptr.item(), 2)
        F.cross_entropy(logits, target).backward()
        self.assertIsNotNone(self.a.grad)
        self.assertIsNone(self.b.grad)
