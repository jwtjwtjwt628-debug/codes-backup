#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
IEFG-CDAN: Information Entropy-aware Fine-Grained Conditional Domain Adversarial Network
基于信息熵感知与细粒度对抗的跨工况故障诊断方法
"""

import logging
import os
import time
import math
import torch
from torch import nn
from torch import optim
import numpy as np

import models
import datasets
from loss.DAN import DAN
from loss.CORAL import CORAL
from models.FineGrainedAdversarialNet import (
    FineGrainedAdversarialNet,
    GlobalDomainDiscriminator,
)


def entropy(input_):
    """Compute per-sample entropy from softmax probabilities."""
    eps = 1e-5
    return -torch.sum(input_ * torch.log(input_ + eps), dim=1)


def entropy_weight(probs, temperature=1.0):
    """
    Compute per-sample weight based on information entropy.
    Low entropy (high confidence) -> high weight.
    """
    H = entropy(probs)
    num_classes = probs.size(1)
    H_normalized = H / np.log(num_classes)  # normalize to [0, 1]
    w = torch.exp(-H_normalized / temperature)
    return w, H


def dual_threshold_mask(probs, tau_high=0.9, tau_low=0.5):
    """
    Dual-threshold robust classification strategy.
    Returns:
        mask_high: (B,) bool - high confidence samples for fine-grained alignment
        mask_mid:  (B,) bool - medium confidence for global alignment only
        mask_low:  (B,) bool - low confidence to discard from fine-grained
        weights:   (B,) float - continuous weight: 1.0 for high, scaled for mid, 0 for low
    """
    max_prob, _ = probs.max(dim=1)
    mask_high = max_prob >= tau_high
    mask_low = max_prob < tau_low
    mask_mid = (~mask_high) & (~mask_low)

    weights = torch.zeros_like(max_prob)
    weights[mask_high] = 1.0
    weights[mask_mid] = (max_prob[mask_mid] - tau_low) / (tau_high - tau_low + 1e-8)
    weights[mask_low] = 0.0

    return mask_high, mask_mid, mask_low, weights


class train_utils_iefg(object):
    def __init__(self, args, save_dir):
        self.args = args
        self.save_dir = save_dir

    def setup(self):
        args = self.args

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.device_count = torch.cuda.device_count()
            logging.info('using {} gpus'.format(self.device_count))
        else:
            self.device = torch.device("cpu")
            self.device_count = 1
            logging.info('using {} cpu'.format(self.device_count))

        # Load datasets
        Dataset = getattr(datasets, args.data_name)
        self.num_classes = Dataset.num_classes
        self.datasets = {}
        if isinstance(args.transfer_task[0], str):
            args.transfer_task = eval("".join(args.transfer_task))
        (self.datasets['source_train'], self.datasets['source_val'],
         self.datasets['target_train'], self.datasets['target_val']) = \
            Dataset(args.data_dir, args.transfer_task, args.normlizetype).data_split(transfer_learning=True)

        self.dataloaders = {
            x: torch.utils.data.DataLoader(
                self.datasets[x], batch_size=args.batch_size,
                shuffle=(x.split('_')[1] == 'train'),
                num_workers=args.num_workers,
                pin_memory=(self.device.type == 'cuda'),
                drop_last=(args.last_batch and x.split('_')[1] == 'train')
            )
            for x in ['source_train', 'source_val', 'target_train', 'target_val']
        }

        # Feature extractor + bottleneck + classifier
        self.model = getattr(models, args.model_name)(args.pretrained)
        if args.bottleneck:
            self.bottleneck_layer = nn.Sequential(
                nn.Linear(self.model.output_num(), args.bottleneck_num),
                nn.ReLU(inplace=True), nn.Dropout()
            )
            feature_dim = args.bottleneck_num
        else:
            feature_dim = self.model.output_num()

        self.classifier_layer = nn.Linear(feature_dim, self.num_classes)
        self.feature_dim = feature_dim

        self.model_all = nn.Sequential(self.model, self.bottleneck_layer, self.classifier_layer) \
            if args.bottleneck else nn.Sequential(self.model, self.classifier_layer)

        # Adversarial networks
        self.max_iter = len(self.dataloaders['source_train']) * (args.max_epoch - args.middle_epoch)

        # Global domain discriminator (DANN-style)
        self.global_disc = GlobalDomainDiscriminator(
            in_feature=feature_dim,
            hidden_size=args.hidden_size,
            max_iter=self.max_iter,
            trade_off=args.trade_off_adversarial,
            lam=args.lam_adversarial,
        )

        # Fine-grained per-class discriminators
        self.fg_disc = FineGrainedAdversarialNet(
            in_feature=feature_dim,
            hidden_size=args.hidden_size // 2,
            num_classes=self.num_classes,
            max_iter=self.max_iter,
            trade_off=args.trade_off_adversarial,
            lam=args.lam_adversarial,
        )

        # Multi-GPU
        if self.device_count > 1:
            self.model = nn.DataParallel(self.model)
            if args.bottleneck:
                self.bottleneck_layer = nn.DataParallel(self.bottleneck_layer)
            self.classifier_layer = nn.DataParallel(self.classifier_layer)
            self.global_disc = nn.DataParallel(self.global_disc)
            self.fg_disc = nn.DataParallel(self.fg_disc)

        # Optimizer
        param_list = [
            {"params": self.model.parameters(), "lr": args.lr},
            {"params": self.classifier_layer.parameters(), "lr": args.lr},
            {"params": self.global_disc.parameters(), "lr": args.lr},
            {"params": self.fg_disc.parameters(), "lr": args.lr},
        ]
        if args.bottleneck:
            param_list.insert(1, {"params": self.bottleneck_layer.parameters(), "lr": args.lr})

        if args.opt == 'sgd':
            self.optimizer = optim.SGD(param_list, lr=args.lr,
                                       momentum=args.momentum, weight_decay=args.weight_decay)
        elif args.opt == 'adam':
            self.optimizer = optim.Adam(param_list, lr=args.lr, weight_decay=args.weight_decay)

        # LR scheduler
        if args.lr_scheduler == 'step':
            steps = [int(s) for s in args.steps.split(',')]
            self.lr_scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, steps, gamma=args.gamma)
        elif args.lr_scheduler == 'exp':
            self.lr_scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, args.gamma)
        elif args.lr_scheduler == 'stepLR':
            self.lr_scheduler = optim.lr_scheduler.StepLR(self.optimizer, int(args.steps), args.gamma)
        elif args.lr_scheduler == 'fix':
            self.lr_scheduler = None

        # Move to device
        self.model.to(self.device)
        if args.bottleneck:
            self.bottleneck_layer.to(self.device)
        self.classifier_layer.to(self.device)
        self.global_disc.to(self.device)
        self.fg_disc.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.bce = nn.BCELoss()
        self.softmax = nn.Softmax(dim=1)

        self.start_epoch = 0

        # Training history for visualization
        self.history = {
            'train_loss': [], 'source_acc': [], 'target_acc': [],
            'entropy_mean': [], 'global_loss': [], 'fg_loss': [],
            'alpha_schedule': [],
        }

    def _curriculum_alpha(self, epoch):
        """
        Curriculum Entropy Gating: controls transition from global to fine-grained alignment.
        epoch < warmup: alpha=0 (global only)
        warmup <= epoch < warmup+ramp: linear ramp from 0 to 1
        epoch >= warmup+ramp: alpha=1 (fine-grained dominant)
        """
        args = self.args
        warmup = args.warmup_epoch
        ramp = args.ramp_epoch
        if epoch < args.middle_epoch:
            return 0.0
        effective_epoch = epoch - args.middle_epoch
        if effective_epoch < warmup:
            return 0.0
        elif effective_epoch < warmup + ramp:
            return (effective_epoch - warmup) / ramp
        else:
            return 1.0

    def train(self):
        args = self.args
        step = 0
        best_acc = 0.0
        batch_count = 0
        batch_loss = 0.0
        batch_acc = 0
        step_start = time.time()

        for epoch in range(self.start_epoch, args.max_epoch):
            logging.info('-' * 5 + 'Epoch {}/{}'.format(epoch, args.max_epoch - 1) + '-' * 5)

            if self.lr_scheduler is not None:
                logging.info('current lr: {}'.format(self.lr_scheduler.get_lr()))

            alpha = self._curriculum_alpha(epoch)
            self.history['alpha_schedule'].append(alpha)
            logging.info('Curriculum alpha: {:.4f}'.format(alpha))

            iter_target = iter(self.dataloaders['target_train'])
            len_target_loader = len(self.dataloaders['target_train'])

            for phase in ['source_train', 'source_val', 'target_val']:
                epoch_start = time.time()
                epoch_acc = 0
                epoch_loss = 0.0
                epoch_length = 0
                epoch_entropy_sum = 0.0
                epoch_entropy_count = 0

                if phase == 'source_train':
                    self.model.train()
                    if args.bottleneck:
                        self.bottleneck_layer.train()
                    self.classifier_layer.train()
                    self.global_disc.train()
                    self.fg_disc.train()
                else:
                    self.model.eval()
                    if args.bottleneck:
                        self.bottleneck_layer.eval()
                    self.classifier_layer.eval()
                    self.global_disc.eval()
                    self.fg_disc.eval()

                for batch_idx, (inputs, labels) in enumerate(self.dataloaders[phase]):
                    if phase != 'source_train' or epoch < args.middle_epoch:
                        inputs = inputs.to(self.device)
                        labels = labels.to(self.device)
                    else:
                        source_inputs = inputs
                        try:
                            target_inputs, _ = next(iter_target)
                        except StopIteration:
                            iter_target = iter(self.dataloaders['target_train'])
                            target_inputs, _ = next(iter_target)
                        inputs = torch.cat((source_inputs, target_inputs), dim=0)
                        inputs = inputs.to(self.device)
                        labels = labels.to(self.device)

                    if (step + 1) % len_target_loader == 0:
                        iter_target = iter(self.dataloaders['target_train'])

                    with torch.set_grad_enabled(phase == 'source_train'):
                        # Forward
                        features = self.model(inputs)
                        if args.bottleneck:
                            features = self.bottleneck_layer(features)
                        outputs = self.classifier_layer(features)

                        if phase != 'source_train' or epoch < args.middle_epoch:
                            logits = outputs
                            loss = self.criterion(logits, labels)
                        else:
                            n_source = labels.size(0)
                            n_target = inputs.size(0) - n_source
                            logits = outputs[:n_source]
                            classifier_loss = self.criterion(logits, labels)

                            # === Source and target features/outputs ===
                            feat_s = features[:n_source]
                            feat_t = features[n_source:]
                            out_t = outputs[n_source:]

                            probs_t = self.softmax(out_t).detach()

                            # === Information entropy weighting ===
                            ent_w_t, H_t = entropy_weight(probs_t, temperature=args.entropy_temperature)
                            epoch_entropy_sum += H_t.sum().item()
                            epoch_entropy_count += H_t.numel()

                            # === Dual-threshold filtering ===
                            _, _, _, threshold_w_t = dual_threshold_mask(
                                probs_t, tau_high=args.tau_high, tau_low=args.tau_low
                            )

                            combined_w_t = ent_w_t * threshold_w_t

                            # Source samples always get full weight
                            ent_w_s = torch.ones(n_source, device=self.device)

                            # === 1. Global adversarial loss (DANN-style, on ALL samples) ===
                            feat_all = torch.cat([feat_s, feat_t], dim=0)
                            domain_label_source = torch.ones(n_source, device=self.device)
                            domain_label_target = torch.zeros(n_target, device=self.device)

                            global_pred = self.global_disc(feat_all).squeeze(-1)
                            global_label = torch.cat([domain_label_source, domain_label_target], dim=0)
                            global_adv_loss = self.bce(global_pred, global_label)

                            # === 2. Fine-grained adversarial loss (entropy-weighted) ===
                            fg_adv_loss = torch.tensor(0.0, device=self.device)
                            if alpha > 0:
                                # Source: use true labels as one-hot
                                source_class_weights = torch.zeros(n_source, self.num_classes, device=self.device)
                                source_class_weights.scatter_(1, labels.unsqueeze(1), 1.0)

                                # Target: use softmax probabilities (soft assignment)
                                target_class_weights = probs_t

                                all_class_weights = torch.cat([source_class_weights, target_class_weights], dim=0)
                                all_entropy_weights = torch.cat([ent_w_s, combined_w_t], dim=0)

                                fg_preds = self.fg_disc(feat_all, all_class_weights)
                                fg_module = self.fg_disc.module if hasattr(self.fg_disc, 'module') else self.fg_disc
                                fg_adv_loss = fg_module.get_loss(
                                    fg_preds, global_label, all_class_weights, all_entropy_weights
                                )

                            # === 3. Target entropy minimization ===
                            probs_t_grad = self.softmax(out_t)
                            ent_min_loss = entropy(probs_t_grad).mean()

                            # === Trade-off scheduling ===
                            progress = (epoch - args.middle_epoch) / max(1, args.max_epoch - args.middle_epoch)
                            lam_global = 2.0 / (1.0 + np.exp(-10 * progress)) - 1.0

                            loss = (classifier_loss
                                    + lam_global * (1.0 - alpha) * global_adv_loss
                                    + lam_global * alpha * fg_adv_loss
                                    + args.lam_entropy * ent_min_loss)

                        pred = logits.argmax(dim=1) if phase != 'source_train' or epoch < args.middle_epoch \
                            else outputs[:labels.size(0)].argmax(dim=1)
                        correct = torch.eq(pred, labels).float().sum().item()
                        loss_temp = loss.item() * labels.size(0)
                        epoch_loss += loss_temp
                        epoch_acc += correct
                        epoch_length += labels.size(0)

                        if phase == 'source_train':
                            self.optimizer.zero_grad()
                            loss.backward()
                            self.optimizer.step()

                            batch_loss += loss_temp
                            batch_acc += correct
                            batch_count += labels.size(0)
                            if step % args.print_step == 0:
                                batch_loss = batch_loss / max(batch_count, 1)
                                batch_acc = batch_acc / max(batch_count, 1)
                                temp_time = time.time()
                                train_time = temp_time - step_start
                                step_start = temp_time
                                batch_time = train_time / args.print_step if step != 0 else train_time
                                sample_per_sec = 1.0 * batch_count / max(train_time, 1e-8)
                                logging.info(
                                    'Epoch: {} [{}/{}], Loss: {:.4f} Acc: {:.4f}, '
                                    '{:.1f} ex/sec {:.2f} sec/batch'.format(
                                        epoch, batch_idx * len(labels),
                                        len(self.dataloaders[phase].dataset),
                                        batch_loss, batch_acc, sample_per_sec, batch_time
                                    ))
                                batch_acc = 0
                                batch_loss = 0.0
                                batch_count = 0
                            step += 1

                epoch_loss = epoch_loss / max(epoch_length, 1)
                epoch_acc = epoch_acc / max(epoch_length, 1)

                logging.info('Epoch: {} {}-Loss: {:.4f} {}-Acc: {:.4f}, Cost {:.1f} sec'.format(
                    epoch, phase, epoch_loss, phase, epoch_acc, time.time() - epoch_start
                ))

                # Record history
                if phase == 'source_train':
                    self.history['train_loss'].append(epoch_loss)
                    self.history['source_acc'].append(epoch_acc)
                    if epoch_entropy_count > 0:
                        self.history['entropy_mean'].append(epoch_entropy_sum / epoch_entropy_count)
                elif phase == 'target_val':
                    self.history['target_acc'].append(epoch_acc)
                    if (epoch_acc > best_acc or epoch > args.max_epoch - 2) and epoch > args.middle_epoch - 1:
                        best_acc = epoch_acc
                        logging.info("save best model epoch {}, acc {:.4f}".format(epoch, epoch_acc))
                        model_state_dic = self.model_all.state_dict()
                        torch.save(model_state_dic,
                                   os.path.join(self.save_dir, '{}-{:.4f}-best_model.pth'.format(epoch, best_acc)))

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # Save history
        history_path = os.path.join(self.save_dir, 'training_history.npz')
        np.savez(history_path, **{k: np.array(v) for k, v in self.history.items()})
        logging.info("Best target accuracy: {:.4f}".format(best_acc))
        return best_acc
