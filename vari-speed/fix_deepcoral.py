"""Fix: run remaining DeepCORAL tasks (D->B, D->C, D->D)"""
import os, sys, random, time
import torch
import numpy as np
import pandas as pd
from torchvision import datasets, transforms

sys.path.insert(0, '.')
from run_comparison import (
    seed_everything, train_and_eval, DATA_DIR, BATCH_SIZE, DEVICE_ID
)

def main():
    device = torch.device(f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes

    results = pd.read_csv('DeepCORAL_Comparison_Matrix.csv', index_col=0)
    print("Current state:")
    print(results)

    remaining = [('D','B'), ('D','C'), ('D','D')]
    for src, tgt in remaining:
        val = results.loc[src, tgt]
        if pd.notna(val) and str(val).strip() and str(val).strip() != 'nan':
            print(f"\n  {src}->{tgt} already done: {val}")
            continue
        print(f"\n  Running {src}->{tgt}...")
        acc = train_and_eval('DeepCORAL', src, tgt, dataset_full, class_names, device)
        results.loc[src, tgt] = f"{acc:.2f}%"
        print(f"  {src}->{tgt}: {acc:.2f}%")
        results.to_csv('DeepCORAL_Comparison_Matrix.csv')

    print("\nDeepCORAL complete:")
    print(results)

if __name__ == '__main__':
    main()
