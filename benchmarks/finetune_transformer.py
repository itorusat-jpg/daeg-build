"""
Transformer fine-tuning benchmark: does DAEG modulation help when
fine-tuning a small pretrained transformer on text classification?

This targets the highest-value audience question: "does my model stay
stable / keep quality when fine-tuned?" — the setting where Adam is the
default and instability/variance is a known pain.

Protocol:
    Model:     distilbert-base-uncased (66M params, HF)
    Dataset:   AG News (4-class topic classification), subsampled to
               --train-size examples for a realistic small-finetune regime
    Optimizers: adam (lr 2e-5), adamw (lr 2e-5), daeg_hybrid (lr 2e-5,
               use_meta_tuner=False)
    Seeds:     42, 123, 456
    Epochs:    3 (standard fine-tune budget)

Same incremental finals.csv + skip logic as full_benchmark.py (rows use
dataset name "agnews_ft"). Point --results-dir at Google Drive on Colab.

Colab:
    !pip -q install transformers datasets
    !python daeg-studio/benchmarks/finetune_transformer.py \
        --results-dir /content/drive/MyDrive/daeg_results

Smoke (CPU, tiny random transformer, no downloads):
    python benchmarks/finetune_transformer.py --smoke
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


N_CLASSES = 4


def load_model_and_data(smoke: bool, train_size: int, seed: int):
    """Returns (model, train_dataset, test_dataset) of token tensors."""
    if smoke:
        from transformers import BertConfig, BertForSequenceClassification
        cfg = BertConfig(vocab_size=200, hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64,
                         max_position_embeddings=64, num_labels=N_CLASSES)
        model = BertForSequenceClassification(cfg)
        g = torch.Generator().manual_seed(0)
        def synth(n):
            ids = torch.randint(1, 200, (n, 32), generator=g)
            y = torch.randint(0, N_CLASSES, (n,), generator=g)
            # plant signal: first token correlates with the label
            ids[:, 0] = y + 1
            return TensorDataset(ids, torch.ones_like(ids), y)
        return model, synth(256), synth(128)

    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer)
    from datasets import load_dataset
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=N_CLASSES)
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    ds = load_dataset("fancyzhx/ag_news")
    rng = np.random.default_rng(seed)
    train_idx = rng.choice(len(ds["train"]), size=train_size, replace=False)
    test_idx = rng.choice(len(ds["test"]), size=2000, replace=False)

    def encode(split, idx):
        rows = split.select(idx.tolist())
        enc = tokenizer(list(rows["text"]), truncation=True, max_length=128,
                        padding="max_length", return_tensors="pt")
        return TensorDataset(enc["input_ids"], enc["attention_mask"],
                             torch.tensor(list(rows["label"])))

    return model, encode(ds["train"], train_idx), encode(ds["test"], test_idx)


def make_optimizer(name: str, model: nn.Module):
    params = model.parameters()
    if name == "adam":
        return torch.optim.Adam(params, lr=2e-5)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=2e-5, weight_decay=1e-2)
    if name == "daeg_hybrid":
        from daeg import AdamWithDAEGModulation
        return AdamWithDAEGModulation(params, lr=2e-5, use_meta_tuner=False)
    raise ValueError(f"unknown optimizer {name!r}")


def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for ids, mask, y in loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            correct += int((logits.argmax(1) == y).sum())
            total += len(y)
    return correct / total


def run_one(optimizer_name, seed, epochs, batch, train_size, results_dir,
            device, smoke, dataset_tag):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, train, test = load_model_and_data(smoke, train_size, seed)
    model.to(device)
    opt = make_optimizer(optimizer_name, model)
    train_dl = DataLoader(train, batch_size=batch, shuffle=True)
    test_dl = DataLoader(test, batch_size=64)

    epochs_csv = os.path.join(results_dir, "epochs.csv")
    acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        losses = []
        for ids, mask, y in train_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            out = model(input_ids=ids, attention_mask=mask, labels=y)
            out.loss.backward()
            opt.step()
            losses.append(float(out.loss.detach()))
        acc = evaluate(model, test_dl, device)
        _append(epochs_csv,
                ["dataset", "optimizer", "seed", "epoch", "train_loss",
                 "test_acc", "sec"],
                [dataset_tag, optimizer_name, seed, epoch,
                 f"{np.mean(losses):.5f}", f"{acc:.5f}",
                 f"{time.time() - t0:.1f}"])
        print(f"  {dataset_tag}/{optimizer_name}/s{seed} epoch "
              f"{epoch}/{epochs}: loss={np.mean(losses):.4f} acc={acc:.4f}",
              flush=True)
    return acc


def _append(path, header, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def _already_done(results_dir, dataset, optimizer, seed) -> bool:
    path = os.path.join(results_dir, "finals.csv")
    if not os.path.exists(path):
        return False
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["dataset"] == dataset and r["optimizer"] == optimizer
                    and int(r["seed"]) == seed):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizers", nargs="+",
                    default=["adam", "adamw", "daeg_hybrid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-size", type=int, default=8000)
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = args.seeds[:1]
        args.epochs = 2
        args.batch = 16

    os.makedirs(args.results_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset_tag = ("smoke_ft" if args.smoke
                   else "agnews_ft" if args.epochs == 3
                   else f"agnews_ft_e{args.epochs}")
    print(f"device={device}  results={os.path.abspath(args.results_dir)}",
          flush=True)

    for opt_name in args.optimizers:
        for seed in args.seeds:
            if _already_done(args.results_dir, dataset_tag, opt_name, seed):
                print(f"skip (done): {dataset_tag}/{opt_name}/s{seed}",
                      flush=True)
                continue
            print(f"run: {dataset_tag}/{opt_name}/s{seed}", flush=True)
            t0 = time.time()
            acc = run_one(opt_name, seed, args.epochs, args.batch,
                          args.train_size, args.results_dir, device,
                          args.smoke, dataset_tag)
            _append(os.path.join(args.results_dir, "finals.csv"),
                    ["dataset", "optimizer", "seed", "final_acc", "best_acc",
                     "total_sec"],
                    [dataset_tag, opt_name, seed, f"{acc:.5f}",
                     f"{acc:.5f}", f"{time.time() - t0:.0f}"])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
