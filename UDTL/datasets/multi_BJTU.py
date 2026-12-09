import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets.SequenceDatasets import dataset
from datasets.sequence_aug import *

signal_size = 256

FAULT_CLASSES = ['Normal', 'G1', 'G3', 'G5', 'LA1', 'LA2', 'M1', 'M2', 'M3', 'M4']

DOMAIN_DIRS = {
    0: '40hz',
    1: '60hz',
    2: '60hz+10kN',
    3: '60hz-10kN',
}

DOMAIN_FILES = {
    0: {
        'Normal': 'Normal_25_40hz.csv', 'G1': 'G1_25_40hz.csv', 'G3': 'G3_25_40hz.csv',
        'G5': 'G5_25_40hz.csv', 'LA1': 'LA1_25_40hz.csv', 'LA2': 'LA2_25_40hz.csv',
        'M1': 'M1_25_40hz.csv', 'M2': 'M2_25_40hz.csv', 'M3': 'M3_25_40hz.csv',
        'M4': 'M4_25_40hz.csv',
    },
    1: {
        'Normal': 'Normal.csv', 'G1': 'G1.csv', 'G3': 'G3.csv',
        'G5': 'G5.csv', 'LA1': 'LA1.csv', 'LA2': 'LA2.csv',
        'M1': 'M1.csv', 'M2': 'M2.csv', 'M3': 'M3.csv', 'M4': 'M4.csv',
    },
    2: {
        'Normal': 'Normal_25_10kN.csv', 'G1': 'G1_25_10kN.csv', 'G3': 'G3_25_10kN.csv',
        'G5': 'G5_25_10kN.csv', 'LA1': 'LA1_25_10kN.csv', 'LA2': 'LA2_25_10kN.csv',
        'M1': 'M1_25_10kN.csv', 'M2': 'M2_25_10kN.csv', 'M3': 'M3_25_10kN.csv',
        'M4': 'M4_25_10kN.csv',
    },
    3: {
        'Normal': 'Normal_25_-10kN.csv', 'G1': 'G1_25_-10kN.csv', 'G3': 'G3_25_-10kN.csv',
        'G5': 'G5_25_-10kN.csv', 'LA1': 'LA1_25_-10kN.csv', 'LA2': 'LA2_25_-10kN.csv',
        'M1': 'M1_25_-10kN.csv', 'M2': 'M2_25_-10kN.csv', 'M3': 'M3_25_-10kN.csv',
        'M4': 'M4_25_-10kN.csv',
    },
}


def get_files(root, domain_ids):
    data = []
    lab = []
    for k_idx, domain_id in enumerate(domain_ids):
        domain_dir = os.path.join(root, DOMAIN_DIRS[domain_id])
        file_map = DOMAIN_FILES[domain_id]
        for class_idx, class_name in enumerate(FAULT_CLASSES):
            filepath = os.path.join(domain_dir, file_map[class_name])
            csv_data = pd.read_csv(filepath, header=None).values
            for row_idx in range(csv_data.shape[0]):
                row = csv_data[row_idx].reshape(-1, 1)
                label = k_idx * 100 + class_idx
                data.append(row)
                lab.append(label)
    return [data, lab]


class BJTU(object):
    num_classes = 10
    inputchannel = 1

    def __init__(self, data_dir, transfer_task, normlizetype="mean-std",
                 source_sample_ratio=1.0, noise_sigma=0.0):
        self.data_dir = data_dir
        self.source_N = transfer_task[0]
        self.target_N = transfer_task[1]
        self.normlizetype = normlizetype
        self.source_sample_ratio = source_sample_ratio
        print('BJTU source_N:', self.source_N, 'target_N:', self.target_N)

        train_transforms = [Reshape(), Normalize(self.normlizetype)]
        if noise_sigma > 0:
            train_transforms.append(AddGaussian(sigma=noise_sigma))
        train_transforms.append(Retype())

        self.data_transforms = {
            'train': Compose(train_transforms),
            'val': Compose([Reshape(), Normalize(self.normlizetype), Retype()]),
        }

    def data_split(self, transfer_learning=True):
        if transfer_learning:
            list_data = get_files(self.data_dir, self.source_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40, stratify=data_pd["label"])

            if self.source_sample_ratio < 1.0:
                train_pd, _ = train_test_split(train_pd,
                    train_size=self.source_sample_ratio,
                    random_state=42, stratify=train_pd["label"])
                print(f'[BJTU source reduction] {len(train_pd)} samples ({self.source_sample_ratio*100:.0f}%)')

            source_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            source_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])

            list_data = get_files(self.data_dir, self.target_N)
            data_pd = pd.DataFrame({"data": list_data[0], "label": list_data[1]})
            train_pd, val_pd = train_test_split(data_pd, test_size=0.2, random_state=40, stratify=data_pd["label"])
            target_train = dataset(list_data=train_pd, transform=self.data_transforms['train'])
            target_val = dataset(list_data=val_pd, transform=self.data_transforms['val'])
            return source_train, source_val, target_train, target_val
