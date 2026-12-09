#!/usr/bin/python
# -*- coding:utf-8 -*-
"""
IEFG-CDAN Training Entry Point
基于信息熵感知与细粒度对抗的跨工况故障诊断
"""

import argparse
import os
from datetime import datetime
from utils.logger import setlogger
import logging
from utils.train_utils_iefg import train_utils_iefg
import torch
import warnings

print(torch.__version__)
warnings.filterwarnings('ignore')


def parse_args():
    parser = argparse.ArgumentParser(description='IEFG-CDAN Training')

    # model and data
    parser.add_argument('--model_name', type=str, default='cnn_features_1d')
    parser.add_argument('--data_name', type=str, default='CWRU')
    parser.add_argument('--data_dir', type=str, default='./data/CWRU',
                        help='CWRU dataset root directory')
    parser.add_argument('--transfer_task', type=list, default=[[3], [0]],
                        help='[source_domains, target_domains]')
    parser.add_argument('--normlizetype', type=str, default='mean-std')

    # training
    parser.add_argument('--cuda_device', type=str, default='0')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint_iefg')
    parser.add_argument('--pretrained', type=bool, default=False)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--bottleneck', type=bool, default=True)
    parser.add_argument('--bottleneck_num', type=int, default=256)
    parser.add_argument('--last_batch', type=bool, default=False)
    parser.add_argument('--hidden_size', type=int, default=1024)

    # IEFG-CDAN specific
    parser.add_argument('--warmup_epoch', type=int, default=10,
                        help='Epochs of pure global alignment before introducing fine-grained')
    parser.add_argument('--ramp_epoch', type=int, default=30,
                        help='Epochs to linearly ramp alpha from 0 to 1')
    parser.add_argument('--entropy_temperature', type=float, default=1.0,
                        help='Temperature for entropy-based weight: lower=sharper')
    parser.add_argument('--tau_high', type=float, default=0.9,
                        help='High confidence threshold for dual-threshold strategy')
    parser.add_argument('--tau_low', type=float, default=0.5,
                        help='Low confidence threshold for dual-threshold strategy')
    parser.add_argument('--lam_entropy', type=float, default=0.1,
                        help='Weight for target entropy minimization loss')
    parser.add_argument('--trade_off_adversarial', type=str, default='Step')
    parser.add_argument('--lam_adversarial', type=float, default=1.0)

    # optimization
    parser.add_argument('--opt', type=str, choices=['sgd', 'adam'], default='adam')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--lr_scheduler', type=str, choices=['step', 'exp', 'stepLR', 'fix'], default='step')
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--steps', type=str, default='150, 250')

    # epochs
    parser.add_argument('--middle_epoch', type=int, default=50,
                        help='Epochs for source-only pretraining before domain adaptation')
    parser.add_argument('--max_epoch', type=int, default=300)
    parser.add_argument('--print_step', type=int, default=50)

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.cuda_device.strip()

    sub_dir = 'IEFG_' + args.model_name + '_' + datetime.strftime(datetime.now(), '%m%d-%H%M%S')
    save_dir = os.path.join(args.checkpoint_dir, sub_dir)
    os.makedirs(save_dir, exist_ok=True)

    setlogger(os.path.join(save_dir, 'train.log'))

    for k, v in args.__dict__.items():
        logging.info("{}: {}".format(k, v))

    trainer = train_utils_iefg(args, save_dir)
    trainer.setup()
    best_acc = trainer.train()
    print(f"\nBest target accuracy: {best_acc:.4f}")
