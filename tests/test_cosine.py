"""CPU checks for the loss, training switch, and upstream model interface."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

import main_lincls
import main_moco
from moco.builder import MoCo
from moco.cosine_infonce import (
    active_mode,
    cosine_infonce_loss,
    negative_weight,
    positive_weight,
)


def loss_for(logits, sim):
    target = torch.zeros(len(logits), dtype=torch.long)
    return cosine_infonce_loss(logits, target, (sim[:, :1], sim[:, 1:]))


def distributed_check(rank, store):
    # The first worker gets no valid rows. DDP must still match the global batch.
    sim = torch.tensor([[0., .4], [.1, .9], [.3, .7], [.6, .2]])
    scale = torch.tensor(5., requires_grad=True)
    expected = loss_for(sim * scale, sim)
    expected_grad = torch.autograd.grad(expected, scale)[0]
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        local = sim.chunk(2)[rank]
        layer = nn.Linear(1, 1, bias=False)
        nn.init.constant_(layer.weight, 5.)
        model = nn.parallel.DistributedDataParallel(layer)
        logits = model(local.unsqueeze(-1)).squeeze(-1)
        loss = loss_for(logits, local)
        loss.backward()
        torch.testing.assert_close(loss, expected.detach())
        torch.testing.assert_close(layer.weight.grad.squeeze(), expected_grad)
    finally:
        dist.destroy_process_group()


class WeightingTests(unittest.TestCase):
    def test_boundaries_and_stop_gradient(self):
        sim = torch.tensor([-.1, .1, .3, .5, .7, .9, 1.], requires_grad=True)
        for fn, expected in (
            (positive_weight, [0., 0., .5, 1., 1., 1., 1.]),
            (negative_weight, [1., 1., 1., 1., .6, .2, .2]),
        ):
            weights = fn(sim)
            self.assertFalse(weights.requires_grad)
            torch.testing.assert_close(weights, torch.tensor(expected))

    def test_switch_and_defaults(self):
        args = main_moco.parser.parse_args(["data"])
        self.assertIsNone(args.cifar)
        self.assertEqual(active_mode(args.cosine_infonce, 30), "off")
        option = main_moco.parser._option_string_actions["--cosine-infonce"]
        self.assertCountEqual(option.choices, ("off", "inside"))
        args = main_moco.parser.parse_args(["data", "--cosine-infonce", "inside"])
        self.assertEqual(active_mode(args.cosine_infonce, 29), "off")
        self.assertEqual(active_mode(args.cosine_infonce, 30), "inside")
        self.assertEqual(active_mode(args.cosine_infonce, 199), "inside")

    def test_loss_and_gradients(self):
        sim = torch.tensor([[0., .4], [.3, .7], [.6, .9]], dtype=torch.double)
        logits = (sim / .2).requires_grad_()
        actual = loss_for(logits, sim)
        pos, neg = logits[1:].exp().unbind(1)
        pos = pos * pos.new_tensor([.5, 1.])
        neg = neg * neg.new_tensor([.6, .2])
        expected = -torch.log(pos / (pos + neg)).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                                   torch.autograd.grad(expected, logits)[0])
        torch.testing.assert_close(logits.detach(), sim / .2)

    def test_zero_rows_and_unit_weights(self):
        sim = torch.tensor([[.1, .7], [-.1, .2]])
        logits = (sim / .2).requires_grad_()
        loss = loss_for(logits, sim)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(torch.autograd.grad(loss, logits)[0].count_nonzero(), 0)
        sim = torch.tensor([[.5, .2], [.7, .3]])
        logits = sim / .2
        expected = F.cross_entropy(logits, torch.zeros(2, dtype=torch.long))
        torch.testing.assert_close(loss_for(logits, sim), expected)

    def test_top5(self):
        scores = torch.eye(8)
        for entry in (main_moco, main_lincls):
            top1, top5 = entry.accuracy(scores, torch.arange(8), (1, 5))
            self.assertEqual((top1.item(), top5.item()), (100., 100.))

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_ddp_valid_mean(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(distributed_check, (Path(folder, "store").as_uri(),), nprocs=2)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_moco_forward(self):
        with tempfile.TemporaryDirectory() as folder:
            dist.init_process_group("gloo", init_method=Path(folder, "store").as_uri(),
                                    rank=0, world_size=1)
            try:
                model = MoCo(lambda num_classes: nn.Linear(3, num_classes), dim=3, K=8, T=.2)
                x = torch.randn(4, 3)
                self.assertEqual(len(model(x, x)), 2)
                old_queue = model.queue.clone()
                logits, target, (pos, neg) = model(x, x, return_cosines=True)
                q = F.normalize(model.encoder_q(x), dim=1)
                torch.testing.assert_close(neg, q @ old_queue)
                torch.testing.assert_close(logits, torch.cat((pos, neg), 1) / .2)
                self.assertFalse(pos.requires_grad or neg.requires_grad)
                self.assertEqual(target.count_nonzero(), 0)
                self.assertEqual(model.queue_ptr.item(), 0)
                cosine_infonce_loss(logits, target, (pos, neg)).backward()
                self.assertIsNotNone(model.encoder_q.weight.grad)
                self.assertIsNone(model.encoder_k.weight.grad)
            finally:
                dist.destroy_process_group()
