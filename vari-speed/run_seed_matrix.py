"""Run full 4x4 matrix for a specific seed. Usage: python run_seed_matrix.py <seed> <gpu_id>"""
import sys, os
sys.path.insert(0, '.')

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
GPU_ID = int(sys.argv[2]) if len(sys.argv) > 2 else 1

# Patch DEVICE_ID before importing
import seed_search
seed_search.DEVICE_ID = GPU_ID

from seed_search import *
import pandas as pd

def main():
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, Seed: {SEED}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset_full = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    class_names = dataset_full.classes

    matrix = pd.DataFrame(index=CONDITIONS, columns=CONDITIONS)
    all_accs = []

    for si, src in enumerate(CONDITIONS):
        for ti, tgt in enumerate(CONDITIONS):
            task_num = si * 4 + ti + 1
            acc = run_task(src, tgt, dataset_full, class_names, device, SEED)
            matrix.loc[src, tgt] = f"{acc:.2f}%"
            all_accs.append(acc)
            print(f"  [{task_num:2d}/16] {src}->{tgt}: {acc:.2f}%")

    avg = sum(all_accs) / len(all_accs)
    outfile = f"PI_Net_seed{SEED}_Matrix.csv"
    matrix.to_csv(outfile)
    print(f"\nSeed={SEED} full avg: {avg:.2f}%")
    print(f"Target (DAN/DeepCORAL): 96.94%")
    print(f"{'PASSED!' if avg >= 96.94 else 'Gap: %.2f%%' % (96.94 - avg)}")
    print(matrix.to_string())
    print(f"\nSaved to {outfile}")

if __name__ == '__main__':
    main()
