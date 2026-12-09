#!/usr/bin/python
# -*- coding:utf-8 -*-

# CWRU single-domain (legacy) and multi-domain (4 working conditions as domains) loaders.
from datasets.CWRU import CWRU
from datasets.multi_CWRU import CWRU as multi_CWRU
# Paderborn University (KAT-DataCenter): 4 working conditions × 6 fault classes, 64 kHz.
from datasets.PU import PU as multi_PU
from datasets.PU import PU
