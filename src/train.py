"""Train the selected Pet and Flowers coursework runs on CUDA."""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms
from torchvision.models import resnet18
from torchvision.datasets import Flowers102, OxfordIIITPet

MODEL = "vit_base_patch16_224.augreg_in21k_ft_in1k"


class Images(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def rows_from(dataset):
    paths = dataset._images if isinstance(dataset, OxfordIIITPet) else dataset._image_files
    return list(zip(paths, dataset._labels))


def prepare(name):
    root = Path("data") / name
    if name == "pet":
        base = OxfordIIITPet(root, split="trainval")
        all_rows = rows_from(base)
        train, val = train_test_split(
            all_rows, test_size=0.1, random_state=42, stratify=base._labels,
        )
        test = rows_from(OxfordIIITPet(root, split="test"))
        names = base.classes
    else:
        train, val, test = [rows_from(Flowers102(root, split=s)) for s in ("train", "val", "test")]
        names = [str(i) for i in range(1, 103)]
    for split, rows in zip(("train", "val", "test"), (train, val, test)):
        path = Path("splits") / name / f"{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("path", "label"))
            writer.writerows(rows)
    return (train, val, test), names


def make_loader(data, batch, shuffle, workers):
    return DataLoader(
        data, batch_size=batch, shuffle=shuffle, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )


def forward(model, images, pool):
    if pool == "patch":
        tokens = model.forward_features(images)
        return model.head(tokens[:, model.num_prefix_tokens:].mean(dim=1))
    return model(images)


@torch.inference_mode()
def features(model, loader):
    vectors, labels = [], []
    model.eval()
    for images, target in loader:
        with torch.autocast("cuda"):
            tokens = model.forward_features(images.cuda(non_blocking=True))
        vectors.append(torch.stack(
            (tokens[:, 0], tokens[:, model.num_prefix_tokens:].mean(dim=1)),
            dim=1,
        ).float().cpu())
        labels.append(target)
    return torch.cat(vectors), torch.cat(labels)


@torch.inference_mode()
def evaluate(model, loader, pool):
    model.eval()
    labels, logits = [], []
    for data, target in loader:
        with torch.autocast("cuda"):
            logits.append(forward(model, data.cuda(non_blocking=True), pool).float().cpu())
        labels.append(target)
    output, target = torch.cat(logits), torch.cat(labels)
    predicted = output.topk(5, dim=1).indices
    top1 = predicted[:, 0]
    return {
        "loss": nn.functional.cross_entropy(output, target).item(),
        "top1": (top1 == target).float().mean().item(),
        "top5": (predicted == target[:, None]).any(1).float().mean().item(),
    }, target.numpy(), top1.numpy()


def model_and_loaders(args, rows, classes, seed):
    pretrained = args.variant != "v1"
    if pretrained:
        import timm
        backbone = timm.create_model(
            MODEL, pretrained=args.weights is None, num_classes=classes,
            **({"drop_path_rate": 0.1} if args.variant == "v4" else {}),
        )
    else:
        backbone = resnet18(weights=None, num_classes=classes)
    if pretrained and args.weights:
        weights = Path(args.weights)
        if weights.suffix == ".npz":
            backbone.load_pretrained(str(weights))
        else:
            from safetensors.torch import load_file
            state = {name: tensor for name, tensor in load_file(str(weights)).items()
                     if not name.startswith("head.")}
            missing, unexpected = backbone.load_state_dict(state, strict=False)
            if set(missing) != {"head.weight", "head.bias"} or unexpected:
                raise ValueError(f"Unexpected checkpoint keys: {missing}, {unexpected}")
    # The assignment uses the recommended ViT weight's normalization on all runs.
    config = timm.data.resolve_model_data_config(backbone) if pretrained else {
        "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5),
    }
    norm = transforms.Normalize(config["mean"], config["std"])
    eval_tf = transforms.Compose([
        transforms.Resize(248), transforms.CenterCrop(224), transforms.ToTensor(), norm,
    ])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.RandAugment(), transforms.ToTensor(), norm,
    ])
    batch = 64 if args.variant == "v1" else 32
    if args.variant == "v2":
        cache = Path("outputs") / args.dataset / "features"
        cache.mkdir(parents=True, exist_ok=True)
        backbone.cuda().requires_grad_(False)
        weight_identity = MODEL
        if args.weights:
            weight_path = Path(args.weights).resolve()
            info = weight_path.stat()
            weight_identity = (str(weight_path), info.st_size, info.st_mtime_ns)
        pool_index = int(args.pool == "patch")

        def cached_features(split, split_rows):
            path = cache / f"{split}.pt"
            identity = ([(str(p), int(y)) for p, y in split_rows], weight_identity)
            stored = torch.load(path, weights_only=True) if path.exists() else {}
            if stored.get("identity") != identity:
                print(f"{args.dataset}: extracting {split} features ({len(split_rows)} images)", flush=True)
                images = make_loader(Images(split_rows, eval_tf), batch, False, args.workers)
                x, y = features(backbone, images)
                temporary = path.with_suffix(".tmp")
                torch.save(dict(identity=identity, x=x, y=y), temporary)
                temporary.replace(path)
            else:
                x, y = stored["x"], stored["y"]
            return TensorDataset(x[:, pool_index], y)

        train_loader = make_loader(cached_features("train", rows[0]), 128, True, 0)
        val_loader = make_loader(cached_features("val", rows[1]), 128, False, 0)
        head = nn.Linear(backbone.num_features, classes).cuda()

        def test_loader():
            # Test features are extracted only after the first head is selected.
            return make_loader(cached_features("test", rows[2]), 128, False, 0)

        return head, train_loader, val_loader, test_loader

    if args.variant == "v4":
        from peft import LoraConfig, get_peft_model
        backbone.set_grad_checkpointing(True)
        backbone = get_peft_model(backbone, LoraConfig(
            r=args.rank, lora_alpha=16, lora_dropout=0.1,
            target_modules=["qkv"], modules_to_save=["head"],
        ))
    model = backbone.cuda()
    train_loader = make_loader(Images(rows[0], train_tf), batch, True, args.workers)
    val_loader = make_loader(Images(rows[1], eval_tf), batch, False, args.workers)
    return model, train_loader, val_loader, lambda: make_loader(
        Images(rows[2], eval_tf), batch, False, args.workers,
    )


def run(args, data, names, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    label = {"v1": "v1", "v2": f"v2_{args.pool}", "v4": f"v4_r{args.rank}"}[args.variant]
    output = Path("outputs") / args.dataset / label / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "test.json").exists():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, train, val, test = model_and_loaders(args, data, len(names), seed)
    params = [p for p in model.parameters() if p.requires_grad]
    learning_rate = 0.05 if args.variant == "v1" else 0.001
    epochs = args.epochs or {"v1": 100, "v2": 30, "v4": 15}[args.variant]
    warmup = {"v1": 5, "v2": 0, "v4": 1}[args.variant]
    if args.variant == "v1":
        optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    else:
        optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.05)
    loss_function = nn.CrossEntropyLoss(label_smoothing=0.1 if args.variant == "v4" else 0)
    scaler = torch.amp.GradScaler("cuda")
    accumulation = 2 if args.variant == "v4" else 1
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        factor = epoch / warmup if epoch <= warmup else (
            0.5 * (1 + math.cos(math.pi * (epoch - warmup - 1) / max(epochs - warmup - 1, 1)))
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * factor
        model.train()
        optimizer.zero_grad(set_to_none=True)
        count = correct = 0
        loss_sum = 0.0
        for step, (images, target) in enumerate(train):
            images, target = images.cuda(non_blocking=True), target.cuda(non_blocking=True)
            with torch.autocast("cuda"):
                logits = model(images)
                loss = loss_function(logits, target)
            group_size = min(accumulation, len(train) - step // accumulation * accumulation)
            scaler.scale(loss / group_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(train):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            count += len(target)
            correct += (logits.detach().argmax(1) == target).sum().item()
            loss_sum += loss.detach().item() * len(target)
        seconds = time.perf_counter() - start
        valid, _, _ = evaluate(model, val, "cls")
        row = dict(epoch=epoch, train_loss=loss_sum/count, train_top1=correct/count,
                   val_loss=valid["loss"], val_top1=valid["top1"],
                   seconds=seconds, images_per_second=count/seconds)
        history.append(row)
        if valid["top1"] > best:
            best = valid["top1"]
            trainable = {name for name, p in model.named_parameters() if p.requires_grad}
            state = model.state_dict()
            selection = state if args.variant == "v1" else {key: state[key] for key in trainable}
            torch.save(selection, output / "best.pt")
        with (output / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
        print(args.dataset, label, seed, row, flush=True)
    peak = torch.cuda.max_memory_allocated()
    model.load_state_dict(torch.load(output / "best.pt", weights_only=True),
                          strict=args.variant != "v4")
    if args.variant == "v4":
        model.set_grad_checkpointing(False)
        model = model.merge_and_unload()
    scores, actual, predicted = evaluate(model, test(), "cls")
    matrix = confusion_matrix(actual, predicted, labels=np.arange(len(names)))
    scores.update(
        macro_f1=f1_score(actual, predicted, labels=np.arange(len(names)), average="macro", zero_division=0),
        val_top1=best, trainable_parameters=sum(p.numel() for p in params),
        peak_training_memory_bytes=peak, mean_epoch_seconds=float(np.mean([row["seconds"] for row in history])),
        per_class_accuracy=dict(zip(names, (matrix.diagonal()/matrix.sum(1).clip(1)).tolist())),
    )
    if args.dataset == "pet":
        is_cat = np.array([name[0].isupper() for name in names])
        # torchvision's class display names are title-cased, so use dataset file casing instead.
        for path, label_id in data[0]:
            is_cat[label_id] = Path(path).name[0].isupper()
        scores["cat_dog_error_rate"] = float(np.mean(is_cat[actual] != is_cat[predicted]))
    np.save(output / "confusion.npy", matrix)
    (output / "test.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("pet", "flowers"))
    parser.add_argument("variant", choices=("v1", "v2", "v4"))
    parser.add_argument("--weights")
    parser.add_argument("--rank", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--pool", choices=("cls", "patch"), default="cls")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 123, 2026))
    args = parser.parse_args()
    data, names = prepare(args.dataset)
    for seed in args.seeds:
        run(args, data, names, seed)


if __name__ == "__main__":
    main()

