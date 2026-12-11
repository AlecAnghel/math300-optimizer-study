"""Reproduce the Fashion-MNIST classifier experiment in a new local directory."""
import argparse
from array import array
from contextlib import contextmanager
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, stdev
import struct
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

MODELS = {"softmax": 7850, "mlp_small": 118282, "mlp_large": 1863690,
          "cnn_small": 20490, "cnn_large": 421898}
SGD_RATES = (.03, .01, .09, .003, .3)
ADAM_RATES = (.001, .001 / 3, .003, .0001, .01)
GRIDS = {"sgd": SGD_RATES, "momentum": SGD_RATES, "adam": ADAM_RATES, "adamw": ADAM_RATES}
EPOCHS, BATCH, TARGET = 15, 128, .85
SWEEP_SEEDS = (521, 742)
REPEATS = ((1171, 2171), (1172, 2172), (1173, 2173))
SPLIT_HASH = ("80367a185fa169f702e4a9b018693a656f63782c10a441450b141106eb3587a1",
              "4c2c2056fb77582c72ce7e7ed3ca5de416bbbd0341e12015ab3a1009c420e4d4")
SWEEP_ORDER_HASH = "63db77b2b17f11224b659faadacab46bb296e48a852e94f0e7ef5a6110a55a7e"
ORDER_HASH = {SWEEP_SEEDS[1]: SWEEP_ORDER_HASH,
              2171: "9911e7d088ebdbcc1349ed4d208ed578c4bd39fd21387bb99035e375ace5a116",
              2172: "d01f6e310bb16770b285e8dc23d8f5c7641fd7469c80c0516f8100761108e77c",
              2173: "3c8636aededf960edee6724d1b2d8263036d5427a3e816e0f9eda5ad97981be5"}
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
ARCHIVES = {
    "train-images-idx3-ubyte.gz": ("8d4fb7e6c68d591d4c3dfef9ec88bf0d", "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "train-labels-idx1-ubyte.gz": ("25c81989df183df01b3e8a0aad5dffbe", "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "t10k-images-idx3-ubyte.gz": ("bef4ecab320f06d8554ea6380940ec79", "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
    "t10k-labels-idx1-ubyte.gz": ("bb300cfdad3c16e7a12a480ee83cd310", "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    """The stage holds the directory lock. A completed file can only be reused identically."""
    if path.exists():
        check(path.read_bytes() == data, f"Existing file differs: {path}")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def writer(out):
    with (out / ".writer").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run_directory(path, stage):
    out = path.resolve()
    root = Path(__file__).resolve().parent
    for ancestor in (root, *root.parents):
        if (ancestor / ".git").exists() or (ancestor / "logs/sweep_v1/protocol.json").is_file():
            root = ancestor
            break
    check(not out.is_relative_to(root), "Choose an output outside the source project.")
    marker = out / "experiment.json"
    identity = {"experiment": "Fashion-MNIST four-optimizer reproduction", "source_sha256": sha(Path(__file__).read_bytes()),
                "models": MODELS, "rates": GRIDS, "epochs": EPOCHS, "batch": BATCH,
                "split_seed": 300, "sweep_seeds": SWEEP_SEEDS, "repeat_seeds": REPEATS,
                "counts": {"train": 50000, "validation": 10000, "test": 10000},
                "momentum": .9, "adam_betas": [.9, .999], "adam_eps": 1e-8, "adamw_decay_all_parameters": .01,
                "other_weight_decay": 0., "target_validation_accuracy": TARGET, "schedule": "constant"}
    if not out.exists() and stage != "evaluate":
        out.mkdir(parents=True)
        publish(marker, encoded(identity))
    check(marker.is_file() and marker.read_bytes() == encoded(identity),
          "Choose a new directory or an existing run from this exact source.")
    return out


def read_data(out, prefix, download):
    import torch
    n = 60000 if prefix == "train" else 10000
    values = []
    for kind, header in (("images-idx3", (2051, n, 28, 28)), ("labels-idx1", (2049, n))):
        name = f"{prefix}-{kind}-ubyte.gz"
        path = out / "data" / name
        if path.is_file():
            raw = path.read_bytes()
        else:
            if not download:
                raise FileNotFoundError(f"Missing {path}. Supply the official file or pass --download.")
            with urlopen(BASE + name, timeout=90) as response:
                raw = response.read()
        check((hashlib.md5(raw).hexdigest(), sha(raw)) == ARCHIVES[name], f"Archive checksum differs: {name}")
        if not path.exists():
            publish(path, raw)
        payload = gzip.decompress(raw)
        start = 4 * len(header)
        check(struct.unpack(">" + "I" * len(header), payload[:start]) == header and
              len(payload) == start + math.prod(header[1:]), f"Unexpected IDX structure: {name}")
        values.append(torch.frombuffer(bytearray(payload[start:]), dtype=torch.uint8))
    x, y = values[0].reshape(n, 28, 28).float().div_(255), values[1].long()
    check(y.bincount().tolist() == [n // 10] * 10, "Class histogram differs.")
    return x, y


def fingerprint(tensors, code):
    digest = hashlib.sha256()
    for t in tensors:
        flat = array(code, t.detach().cpu().reshape(-1).tolist())
        if sys.byteorder != "little":
            flat.byteswap()
        digest.update(flat.tobytes())
    return digest.hexdigest()


def split(labels):
    import torch
    rng = torch.Generator().manual_seed(300)
    train, val = [], []
    for category in range(10):
        idx = torch.where(labels == category)[0]
        idx = idx[torch.randperm(len(idx), generator=rng)]
        train.append(idx[1000:])
        val.append(idx[:1000])
    train, val = torch.cat(train), torch.cat(val)
    check((fingerprint([train], "q"), fingerprint([val], "q")) == SPLIT_HASH, "Split hash mismatch.")
    return train, val


def schedule(train, seed, device):
    import torch
    rng = torch.Generator().manual_seed(seed)
    epochs = [train[torch.randperm(len(train), generator=rng)] for _ in range(EPOCHS)]
    signature = fingerprint(epochs, "q")
    check(signature == ORDER_HASH[seed], "Minibatch order differs from the protocol.")
    return [e.to(device) for e in epochs], signature


def make_model(name):
    from torch import nn
    if name == "softmax":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    if name.startswith("mlp"):
        w = 128 if name == "mlp_small" else 1024
        return nn.Sequential(nn.Flatten(), nn.Linear(784, w), nn.ReLU(), nn.Linear(w, w),
                             nn.ReLU(), nn.Linear(w, 10))
    w = 16 if name == "cnn_small" else 128
    return nn.Sequential(nn.Conv2d(1, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(w, 2*w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(2*w*7*7, 10))


def optimizer(model, name, rate):
    import torch
    if name in ("sgd", "momentum"):
        return torch.optim.SGD(model.parameters(), lr=rate, momentum=.9 if name == "momentum" else 0.,
                               weight_decay=0., dampening=0., nesterov=False)
    cls = torch.optim.AdamW if name == "adamw" else torch.optim.Adam
    return cls(model.parameters(), lr=rate, betas=(.9, .999), eps=1e-8,
               weight_decay=.01 if name == "adamw" else 0., amsgrad=False)


def environment(choice):
    import torch
    check(str(torch.__version__).split("+")[0] == "2.11.0", "Use PyTorch 2.11.0 for the recorded training APIs.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if choice == "auto" else choice
    if device == "cuda":
        check(torch.cuda.is_available() and torch.backends.cudnn.is_available(), "CUDA/cuDNN unavailable.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.set_num_threads(4)
    check(torch.get_default_dtype() == torch.float32, "Expected float32.")
    info = dict(device=device, os=platform.system(), python=platform.python_version(),
                torch=str(torch.__version__), precision="float32", threads=4)
    if device == "cuda":
        info.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    conv_precision=torch.backends.cudnn.conv.fp32_precision, matmul_precision=torch.backends.cuda.matmul.fp32_precision,
                    deterministic_cudnn=torch.backends.cudnn.deterministic, benchmark=torch.backends.cudnn.benchmark)
    return device, info


def logits(model, x, cnn):
    import torch
    if cnn:
        x = x.unsqueeze(1).contiguous(memory_format=torch.channels_last)
    return model(x)


def fit(identity, x, y, val, orders, device, test=None):
    import torch
    from torch.nn import functional as F
    torch.manual_seed(identity["init"])
    name = identity["model"]
    cnn = name.startswith("cnn")
    model = make_model(name).to(device)
    if cnn:
        model.to(memory_format=torch.channels_last)
    opt = optimizer(model, identity["optimizer"], identity["lr"])
    count = sum(p.numel() for p in model.parameters())
    check(count == MODELS[name], f"Parameter count differs for {name}")
    record = dict(**identity, status="complete", params=count, weights_sha256=fingerprint(model.parameters(), "f"),
                  history=[], updates=0, first_target_epoch=None, updates_to_target=None, seconds_to_target=None)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    elapsed = 0.
    for epoch, order in enumerate(orders, 1):
        start = perf_counter()
        model.train()
        losses = torch.zeros((), device=device)
        hits = torch.zeros((), dtype=torch.int64, device=device)
        for idx in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            z = logits(model, x[idx], cnn)
            loss = F.cross_entropy(z, y[idx])
            loss.backward()
            opt.step()
            losses += loss.detach() * len(idx)
            hits += (z.detach().argmax(1) == y[idx]).sum()
            record["updates"] += 1
        if device == "cuda":
            torch.cuda.synchronize()
        train_seconds = perf_counter() - start
        train_loss = losses.item() / len(order)
        start = perf_counter()
        model.eval()
        val_loss = torch.zeros((), device=device)
        correct = torch.zeros((), dtype=torch.int64, device=device)
        with torch.inference_mode():
            for idx in val.split(512):
                z = logits(model, x[idx], cnn)
                val_loss += F.cross_entropy(z, y[idx]) * len(idx)
                correct += (z.argmax(1) == y[idx]).sum()
        loss_v, count_v = val_loss.item()/len(val), correct.item()
        val_seconds = perf_counter() - start
        elapsed += train_seconds + val_seconds
        if not math.isfinite(train_loss) or not math.isfinite(loss_v):
            record.update(status="nonfinite", failure_epoch=epoch, reason="Nonfinite training or validation loss")
            break
        acc = count_v / len(val)
        if acc >= TARGET and record["first_target_epoch"] is None:
            record.update(first_target_epoch=epoch, updates_to_target=record["updates"], seconds_to_target=elapsed)
        record["history"].append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=hits.item()/len(order),
                                     validation_loss=loss_v, validation_correct=count_v, validation_accuracy=acc,
                                     train_seconds=train_seconds, validation_seconds=val_seconds, cumulative_seconds=elapsed))
    record.update(train_validation_seconds=elapsed,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
    if test is not None and record["status"] == "complete":
        scored_at = perf_counter()
        xt, yt = test
        predictions = []
        loss_sum = torch.zeros((), device=device)
        with torch.inference_mode():
            for xb, yb in zip(xt.split(512), yt.split(512)):
                z = logits(model, xb, cnn)
                predictions.append(z.argmax(1))
                loss_sum += F.cross_entropy(z, yb, reduction="sum")
        pred = torch.cat(predictions)
        cm = torch.bincount(10*yt + pred, minlength=100).reshape(10, 10)
        record.update(test_correct=int(cm.trace().item()), test_loss=loss_sum.item()/len(yt), confusion=cm.tolist())
        record["test_seconds"] = perf_counter() - scored_at
        if name == "cnn_large" and identity["optimizer"] in ("adam", "adamw") and 5 in identity["budgets"] and identity["init"] == REPEATS[0][0]:
            record["predictions"] = pred.tolist()
    return record


def load_record(path):
    obj = read(path)
    check(sha(encoded(obj["record"])) == obj["sha256"], f"Corrupt record: {path}")
    return obj["record"]


def trial(path, identity, x, y, val, orders, device, test=None):
    import torch
    if path.exists():
        row = load_record(path)
    else:
        try:
            row = fit(identity, x, y, val, orders, device, test)
        except torch.OutOfMemoryError as exc:
            row = dict(**identity, status="oom", reason=str(exc), history=[], updates=None)
        publish(path, encoded({"record": row, "sha256": sha(encoded(row))}))
    check(all(row[k] == v for k, v in identity.items()), f"Record identity differs: {path}")
    print(f"{path.stem}: {row['status']}", flush=True)
    return row


def selection(out):
    settings, unavailable, hashes = [], [], {}
    for name, method in itertools.product(MODELS, GRIDS):
        rows = []
        for number, rate in enumerate(GRIDS[method], 1):
            path = out / "validation" / f"{name}_{method}_{number}.json"
            row = load_record(path)
            check((row["model"], row["optimizer"], row["trial"], row["lr"]) == (name, method, number, rate),
                  "Unexpected validation configuration.")
            check((row["init"], row["order"], row["order_sha256"]) == (*SWEEP_SEEDS, SWEEP_ORDER_HASH),
                  "Validation seed or minibatch order differs.")
            if row["status"] == "complete":
                check(len(row["history"]) == 15 and row["updates"] == 5865 and
                      0 <= row["history"][-1]["validation_correct"] <= 10000, "Incomplete validation result.")
            else:
                check(row["status"] in ("oom", "nonfinite"), "Unknown failure status.")
            hashes[path.name] = sha(path.read_bytes())
            rows.append(row)
        for budget in (1, 5):
            valid = [r for r in rows[:budget] if r["status"] == "complete"]
            if not valid:
                unavailable.append([name, method, budget])
                continue
            best = max(valid, key=lambda r: (r["history"][-1]["validation_correct"], -r["trial"]))
            if budget == 5 and settings and (settings[-1]["model"], settings[-1]["optimizer"],
                    settings[-1]["trial"]) == (name, method, best["trial"]):
                settings[-1]["budgets"].append(5)
            else:
                settings.append(dict(model=name, optimizer=method, trial=best["trial"], lr=best["lr"], budgets=[budget]))
    return dict(validation_sha256=hashes, settings=settings, unavailable=unavailable, seeds=[list(s) for s in REPEATS],
                expected_repeats=len(settings)*len(REPEATS), benchmark="Previously viewed official Fashion-MNIST test set")


def stage(out, evaluate, download, choice):
    lock_path = out / "locked_settings.json"
    if evaluate or lock_path.exists():
        lock = read(lock_path)
        check(lock == selection(out), "Settings lock differs from the completed validation records.")
        if not evaluate:
            print(f"Validation complete. {len(lock['settings'])} settings are locked.")
            return
    device, info = environment(choice)
    publish(out / "environment.json", encoded(info))
    x, y = read_data(out, "train", download)
    train, val = split(y)
    x, y, val = x.to(device), y.to(device), val.to(device)
    folder = out / ("repeats" if evaluate else "validation")
    folder.mkdir(exist_ok=True)
    seed_pairs = REPEATS if evaluate else [SWEEP_SEEDS]
    orders = {init: schedule(train, order, device) for init, order in seed_pairs}
    # Read the official benchmark only after the fresh selection lock has been checked.
    if evaluate:
        xt, yt = read_data(out, "t10k", download)
        test = (xt.to(device), yt.to(device))
        cases = lock["settings"]
    else:
        test = None
        cases = [dict(model=m, optimizer=o, trial=i+1, lr=grid[i])
                 for m in MODELS for i in range(5) for o, grid in GRIDS.items()]
    rows, starts = [], {}
    for setting_id, case in enumerate(cases, 1):
        for init, order in seed_pairs:
            batches, signature = orders[init]
            identity = dict(**case, init=init, order=order, order_sha256=signature, environment_sha256=sha(encoded(info)))
            if evaluate:
                identity["lock_sha256"] = sha(lock_path.read_bytes())
                key = f"setting{setting_id:02d}_seed{init}"
            else:
                key = f"{case['model']}_{case['optimizer']}_{case['trial']}"
            row = trial(folder / (key + ".json"), identity, x, y, val, batches, device, test)
            if row["status"] != "oom":
                k = (case["model"], init)
                check(starts.setdefault(k, row["weights_sha256"]) == row["weights_sha256"], "Starting weights differ.")
            rows.append(row)
    if evaluate:
        summary = summarize(cases, rows)
        publish(out / "test_summary.json", encoded(summary))
        print(f"Saved {len(rows)} repeat records and {len(summary['scores'])} model/optimizer/budget summaries.")
    else:
        lock = selection(out)
        publish(lock_path, encoded(lock))
        print(f"Locked {len(lock['settings'])} configurations for {lock['expected_repeats']} fresh repeats.")


def summarize(cases, rows):
    scores, winners = [], []
    for case in cases:
        runs = [r for r in rows if all(r[k] == case[k] for k in ("model", "optimizer", "trial"))]
        counts = [r.get("test_correct") for r in runs]
        complete = len(counts) == 3 and None not in counts
        for budget in case["budgets"]:
            scores.append(dict(model=case["model"], optimizer=case["optimizer"], budget=budget, lr=case["lr"],
                               seed_correct_out_of_10000=counts, mean_pct=mean(counts)/100 if complete else None,
                               sample_sd_pp=stdev(counts)/100 if complete else None,
                               correct_sum=sum(counts) if complete else None))
    for name, budget in itertools.product(MODELS, (1, 5)):
        panel = [s for s in scores if s["model"] == name and s["budget"] == budget and s["correct_sum"] is not None]
        leaders = [s["optimizer"] for s in panel if s["correct_sum"] == max(p["correct_sum"] for p in panel)]
        winners.append(dict(model=name, budget=budget, complete_three_seed_panels=len(panel), leaders=leaders))
    return {"scores": scores, "winners": winners}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "prepare", "sweep", "evaluate"])
    parser.add_argument("--out", type=Path, help="new independent output directory, reused on resume")
    parser.add_argument("--download", action="store_true", help="fetch this stage's missing official archives")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    if args.stage == "plan":
        print("100 validation runs: 5 classifiers x 4 optimizers x 5 constant rates; 15 epochs, batch 128.")
        print("Classifiers:", ", ".join(MODELS))
        for name, rates in GRIDS.items():
            print(name, rates)
        print("Sweep init/order", SWEEP_SEEDS, "| repeat init/order", REPEATS)
        print("Freeze preset and best-of-five rates on validation before opening official test data.")
        return
    if args.out is None:
        parser.error("--out is required for this stage")
    out = run_directory(args.out, args.stage)
    with writer(out):
        (out / "data").mkdir(exist_ok=True)
        if args.stage == "prepare":
            print("Run initialized. Place official .gz files in", out / "data")
        else:
            stage(out, args.stage == "evaluate", args.download, args.device)


if __name__ == "__main__":
    main()

