#!/usr/bin/env python
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import argparse
import builtins
import math
import os
import random
import shutil
import time
import warnings

import torch
import json
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models

import moco.loader
import moco.builder
import moco.transition

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('--image-size', default=32, type=int, help='transform output image size')
parser.add_argument('--norm-mean', default=[0.4914, 0.4822, 0.4465], nargs=3, type=float, help='RGB normalization mean')
parser.add_argument('--norm-std', default=[0.2023, 0.1994, 0.201], nargs=3, type=float, help='RGB normalization standard deviation')
parser.add_argument('--stem', default='cifar', choices=['cifar', 'standard'], help='ResNet input stem; cifar uses 3x3 stride 1 without maxpool')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet50',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet50)')
parser.add_argument('-j', '--workers', default=32, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=200, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr', '--learning-rate', default=0.03, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--schedule', default=[120, 160], nargs='*', type=int,
                    help='learning rate schedule (when to drop lr by 10x)')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum of SGD solver')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--output-dir', default='runs/checkpoints/pretrain', type=str, metavar='DIR',
                    help='directory for saving checkpoints (default: runs/checkpoints/pretrain)')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs. This is the '
                         'fastest way to use PyTorch for either single node or '
                         'multi node data parallel training')

# moco specific configs:
parser.add_argument('--moco-dim', default=128, type=int,
                    help='feature dimension (default: 128)')
parser.add_argument('--moco-k', default=65536, type=int,
                    help='queue size; number of negative keys (default: 65536)')
parser.add_argument('--moco-m', default=0.999, type=float,
                    help='moco momentum of updating key encoder (default: 0.999)')
parser.add_argument('--moco-t', default=0.07, type=float,
                    help='softmax temperature (default: 0.07)')

# options for moco v2
parser.add_argument('--mlp', action='store_true',
                    help='use mlp head')
parser.add_argument('--aug-plus', action='store_true',
                    help='use moco v2 data augmentation')
parser.add_argument('--augmentation', default='legacy',
                    choices=('legacy', 'weak', 'rsa-strong'),
                    help='legacy follows --aug-plus; weak selects current weak aug; '
                         'rsa-strong selects RSA aggressive two-view augmentation')
parser.add_argument('--cos', action='store_true',
                    help='use cosine lr schedule')

# options for transition-matrix corrected pair loss
parser.add_argument('--tm-enable', action='store_true',
                    help='use transition-matrix corrected pair BCE after warmup')
parser.add_argument('--tm-warmup-epochs', default=10, type=int,
                    help='epochs trained with standard MoCo before TM loss')
parser.add_argument('--tm-sim-threshold', default=0.5, type=float,
                    help='raw cosine similarity threshold for estimating Ts')
parser.add_argument('--tm-ema', default=0.9, type=float,
                    help='EMA momentum for epoch-level Ts estimates')
parser.add_argument('--tm-lambda-neg', default=1.0, type=float,
                    help='negative-pair loss weight in TM-BCE')
parser.add_argument('--tm-pair-temperature', default=1.0, type=float,
                    help='temperature for sigmoid pair probability in TM-BCE')

parser.add_argument('--tm-identity', action='store_true',
                    help='use identity transition matrix for BCE no-correction ablation')
parser.add_argument('--tm-infonce', action='store_true',
                    help='use transition-reweighted InfoNCE instead of TM-BCE after warmup')
parser.add_argument('--tm-fixed-alpha', default=None, type=float,
                    help='fixed positive-to-negative flip probability; requires --tm-fixed-beta')
parser.add_argument('--tm-fixed-beta', default=None, type=float,
                    help='fixed negative-to-positive flip probability; requires --tm-fixed-alpha')


def main():
    args = parser.parse_args()
    if args.image_size <= 0 or any(std <= 0 for std in args.norm_std):
        parser.error("image-size and normalization standard deviations must be positive")
    fixed_rates = (args.tm_fixed_alpha, args.tm_fixed_beta)
    if any(rate is not None for rate in fixed_rates):
        if any(rate is None for rate in fixed_rates):
            parser.error('--tm-fixed-alpha and --tm-fixed-beta must be supplied together')
        if not all(0.0 <= rate <= 1.0 for rate in fixed_rates):
            parser.error('fixed transition probabilities must lie in [0, 1]')
        if not args.tm_enable or args.tm_identity:
            parser.error('fixed probabilities require --tm-enable and cannot use --tm-identity')

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        # Since we have ngpus_per_node processes per node, the total world_size
        # needs to be adjusted accordingly
        args.world_size = ngpus_per_node * args.world_size
        # Use torch.multiprocessing.spawn to launch distributed processes: the
        # main_worker process function
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        # Simply call main_worker function
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):

    if args.seed is not None:
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    args.gpu = gpu

    # suppress printing if not master
    if args.multiprocessing_distributed and args.gpu != 0:
        def print_pass(*args):
            pass
        builtins.print = print_pass

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            # For multiprocessing distributed training, rank needs to be the
            # global rank among all the processes
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    # create model
    print("=> creating model '{}'".format(args.arch))
    model = moco.builder.MoCo(
        models.__dict__[args.arch],
        args.moco_dim, args.moco_k, args.moco_m, args.moco_t, args.mlp,
        stem=args.stem)
    print(model)

    if args.distributed:
        # For multiprocessing distributed, DistributedDataParallel constructor
        # should always set the single device scope, otherwise,
        # DistributedDataParallel will use all available devices.
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            # When using a single GPU per process and per
            # DistributedDataParallel, we need to divide the batch size
            # ourselves based on the total number of GPUs we have
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        else:
            model.cuda()
            # DistributedDataParallel will divide and allocate batch_size to all
            # available GPUs if device_ids are not set
            model = torch.nn.parallel.DistributedDataParallel(model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        # comment out the following line for debugging
        raise NotImplementedError("Only DistributedDataParallel is supported.")
    else:
        # AllGather implementation (batch shuffle, queue update, etc.) in
        # this code only supports DistributedDataParallel.
        raise NotImplementedError("Only DistributedDataParallel is supported.")

    # define loss function (criterion) and optimizer
    criterion = nn.CrossEntropyLoss().cuda(args.gpu)
    tm_estimator = None
    fixed_transition = None
    if args.tm_enable:
        device = next(model.parameters()).device
        if args.tm_fixed_alpha is not None:
            fixed_transition = moco.transition.build_transition_matrix(
                args.tm_fixed_alpha, args.tm_fixed_beta, device=device)
        elif args.tm_identity:
            fixed_transition = moco.transition.build_transition_matrix(
                0.12, 0.02, device=device)
        else:
            tm_estimator = moco.transition.EpochTransitionEstimator(
                threshold=args.tm_sim_threshold, ema=args.tm_ema)
        print("=> using {} transition correction after {} warmup epochs".format(
            'fixed' if fixed_transition is not None else 'epoch-level',
            args.tm_warmup_epochs))
        if fixed_transition is not None:
            print('=> fixed transition matrix:', fixed_transition)

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if tm_estimator is not None and checkpoint.get('tm_state') is not None:
                tm_estimator.load_state_dict(checkpoint['tm_state'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    cudnn.benchmark = args.seed is None

    # Data loading code
    traindir = os.path.join(args.data, 'train')
    #normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                                 std=[0.229, 0.224, 0.225])
    normalize = transforms.Normalize(mean=args.norm_mean, std=args.norm_std)

    if args.augmentation == 'rsa-strong':
        augmentation = moco.loader.rsa_strong_augmentation(args.image_size, normalize)
    elif args.augmentation == 'weak' or args.aug_plus:
        augmentation = [
            transforms.RandomResizedCrop(
                size=args.image_size,
                scale=(0.6, 1.0),
                ratio=(3/4, 4/3),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.02)
            ], p=0.5),

            # A档不加灰度，不加模糊
            transforms.ToTensor(),
            normalize,
        ]
    else:
        augmentation = [
            transforms.RandomResizedCrop(args.image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ]


    
    # if args.aug_plus:
    #     # MoCo v2's aug: similar to SimCLR https://arxiv.org/abs/2002.05709
    #     augmentation = [
    #         transforms.RandomResizedCrop(32, scale=(0.08, 1.)),
    #         transforms.RandomApply([
    #             transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)  # not strengthened
    #         ], p=0.8),
    #         transforms.RandomGrayscale(p=0.2),
    #         transforms.RandomApply([moco.loader.GaussianBlur([.1, 2.])], p=0.5),
    #         transforms.RandomHorizontalFlip(),
    #         transforms.ToTensor(),
    #         normalize
    #     ]
    # else:
    #     [
    #     # MoCo v1's aug: the same as InstDisc https://arxiv.org/abs/1805.01978

    #         transforms.RandomResizedCrop(32, scale=(0.2, 1.)),
    #         transforms.RandomGrayscale(p=0.2),
    #         transforms.ColorJitter(0.4, 0.4, 0.4, 0.4),
    #         transforms.RandomHorizontalFlip(),
    #         transforms.ToTensor(),
    #         normalize
    #     ]

    print('=> pretraining augmentation: {} {}'.format(args.augmentation, augmentation))
    train_dataset = datasets.ImageFolder(
        traindir,
        moco.loader.TwoCropsTransform(transforms.Compose(augmentation)))

    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        adjust_learning_rate(optimizer, epoch, args)

        # train for one epoch
        epoch_started = time.time()
        metrics = train(train_loader, model, criterion, optimizer, epoch, args,
                        tm_estimator, fixed_transition)
        metrics.update(epoch=epoch, seconds=time.time() - epoch_started)

        tm_state = None
        if tm_estimator is not None:
            tm_stats = tm_estimator.finalize_epoch()
            tm_state = tm_estimator.state_dict()
            metrics['estimated_alpha'] = tm_estimator.alpha
            metrics['estimated_beta'] = tm_estimator.beta
            print("Epoch: [{}] estimated Ts alpha {:.4f} beta {:.4f} "
                  "epoch_alpha {:.4f} epoch_beta {:.4f} "
                  "mean_pos {:.4f} mean_neg {:.4f}"
                  .format(epoch, tm_stats['alpha'], tm_stats['beta'],
                          tm_stats['epoch_alpha'], tm_stats['epoch_beta'],
                          tm_stats['mean_pos_sim'], tm_stats['mean_neg_sim']))

        if not args.multiprocessing_distributed or (args.multiprocessing_distributed
                and args.rank % ngpus_per_node == 0):
            os.makedirs(args.output_dir, exist_ok=True)
            metrics_path = os.path.join(args.output_dir, 'epoch_metrics.jsonl')
            with open(metrics_path, 'w' if epoch == 0 else 'a') as metrics_file:
                metrics_file.write(json.dumps(metrics) + '\n')
            checkpoint_state = {
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'optimizer' : optimizer.state_dict(),
            }
            if tm_state is not None:
                checkpoint_state['tm_state'] = tm_state
            save_checkpoint(checkpoint_state, is_best=False,
                            filename=os.path.join(
                                args.output_dir,
                                'checkpoint_{:04d}.pth.tar'.format(epoch)))

def transition_reweighted_infonce_loss(output, target, transition_matrix):
    """
    output: [B, 1 + K], already divided by moco_t
    target: [B], all zeros

    transition_matrix order assumed [negative, positive]:
        T = [[p_nn, p_np],
             [p_pn, p_pp]]

    loss:
        -log p_pp exp(s_pos) /
             [p_pp exp(s_pos) + p_nn sum_j exp(s_neg_j)]
    """
    eps = 1e-12

    # 1. K+1-way InfoNCE logits -> probabilities
    probs = torch.softmax(output, dim=1)

    # 2. probability assigned to designated positive
    p_pos = probs.gather(1, target.unsqueeze(1)).squeeze(1)

    # 3. aggregate probability mass of all negatives
    p_neg = 1.0 - p_pos

    # 4. transition rates
    alpha = transition_matrix[1, 0].detach()
    beta = transition_matrix[0, 1].detach()

    # 5. forward correction
    # P(observed positive)
    observed_pos_prob = (
        (1.0 - alpha) * p_pos
        + beta * p_neg
    )

    loss = -torch.log(observed_pos_prob.clamp(min=eps))
    return loss.mean()

def train(train_loader, model, criterion, optimizer, epoch, args,
          tm_estimator=None, fixed_transition=None):

    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    pos_sim_meter = AverageMeter('PosSim', ':.3f')
    neg_sim_meter = AverageMeter('NegSim', ':.3f')
    alpha_meter = AverageMeter('Alpha', ':.3f')
    beta_meter = AverageMeter('Beta', ':.3f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1, top5,
         pos_sim_meter, neg_sim_meter, alpha_meter, beta_meter],
        prefix="Epoch: [{}]".format(epoch))

    # switch to train mode
    model.train()

    end = time.time()
    for i, (images, _) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.gpu is not None:
            images[0] = images[0].cuda(args.gpu, non_blocking=True)
            images[1] = images[1].cuda(args.gpu, non_blocking=True)

        # compute output
        output, target, pair_stats = model(im_q=images[0], im_k=images[1])
        if tm_estimator is not None:
            tm_estimator.update_batch_stats(
                pair_stats['pos_sim'], pair_stats['neg_sim'])

        transition_matrix = fixed_transition
        if tm_estimator is not None and tm_estimator.has_transition():
            transition_matrix = tm_estimator.matrix(device=output.device)
        if epoch >= args.tm_warmup_epochs and transition_matrix is not None:
            if args.tm_infonce:
                loss = transition_reweighted_infonce_loss(
                    output, target, transition_matrix)
            else:
                loss = moco.transition.transition_corrected_pair_bce_loss(
                    pair_stats['pos_sim'],
                    pair_stats['neg_sim'],
                    transition_matrix,
                    lambda_neg=args.tm_lambda_neg,
                    pair_temperature=args.tm_pair_temperature)
        else:
            loss = criterion(output, target)

        # acc1/acc5 are (K+1)-way contrast classifier accuracy
        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), images[0].size(0))
        top1.update(acc1[0], images[0].size(0))
        top5.update(acc5[0], images[0].size(0))
        pos_sim_meter.update(pair_stats['pos_sim'].mean().item(), images[0].size(0))
        neg_sim_meter.update(pair_stats['neg_sim'].mean().item(), images[0].size(0))
        if transition_matrix is not None:
            alpha_meter.update(transition_matrix[1, 0].item(), images[0].size(0))
            beta_meter.update(transition_matrix[0, 1].item(), images[0].size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    corrected = epoch >= args.tm_warmup_epochs and transition_matrix is not None
    return dict(matrix_alpha=transition_matrix[1, 0].item() if transition_matrix is not None else None,
                matrix_beta=transition_matrix[0, 1].item() if transition_matrix is not None else None,
                loss=losses.avg, contrast_acc1=float(top1.avg),
                contrast_acc5=float(top5.avg), corrected=corrected,
                used_alpha=transition_matrix[1, 0].item() if corrected else None,
                used_beta=transition_matrix[0, 1].item() if corrected else None)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate based on schedule"""
    lr = args.lr
    if args.cos:  # cosine lr schedule
        lr *= 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
    else:  # stepwise lr schedule
        for milestone in args.schedule:
            lr *= 0.1 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()
