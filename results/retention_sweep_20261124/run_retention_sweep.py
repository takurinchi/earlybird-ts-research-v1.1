"""Dense-only, independent retention/seed runs using the pinned v1.1 source."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import deque

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source_snapshot'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import yaml
from data.cifar10 import create_loaders
from models.cifar_vgg import create_vgg16_bn
from pruning.mask_generator import bn_channel_masks
from earlybird.stability_detector import StabilityDetector
from earlybird.mask_distance import _flatten_masks
from training.builders import build_optimizer, build_scheduler
from training.trainer import train_epoch
from evaluation.classification import evaluate_classifier
from utils.seed import set_seed


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def append_csv(path, row):
    exists = path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def jaccard(a, b):
    union = int((a | b).sum())
    return float((a != b).sum()) / union if union else 0.0


def detect_loop(model, detector, retention, max_epochs, train, observe):
    history = deque(maxlen=detector.mask_window - 1)
    # Same pre-training observation times as the reference: 0..max_epochs-1.
    for completed in range(max_epochs):
        masks = bn_channel_masks(model, round(1.0 - retention, 2))
        flat = _flatten_masks(masks)
        jac = [jaccard(old, flat) for old in history]
        detected = detector.update(completed, masks)
        observe(completed, masks, flat, detector.last_distances, jac, detected)
        history.append(flat.clone())
        if detected:
            return completed, masks
        train(completed + 1)
    return None, None


def run_one(out, config, retention, seed, data_root, max_epochs):
    set_seed(seed, deterministic=False)  # Matches v1.1 dense detection baseline.
    device = torch.device('cuda')
    start = time.perf_counter()
    loaders = create_loaders(root=str(data_root), batch_size=256, seed=seed, num_workers=0)
    model = create_vgg16_bn(num_classes=10).to(device)
    initial_digest = hashlib.sha256()
    for p in model.state_dict().values():
        initial_digest.update(p.detach().cpu().numpy().tobytes())
    optimizer = build_optimizer(model, config['training'])
    scheduler = build_scheduler(optimizer, config['training'])
    criterion = torch.nn.CrossEntropyLoss()
    detector = StabilityDetector(threshold=0.1, mask_window=5)
    completed_epochs = 0
    last_validation = {}
    training_seconds = 0.0
    final_retention = None

    def train(epoch):
        nonlocal completed_epochs, last_validation, training_seconds
        torch.cuda.synchronize()
        begin = time.perf_counter()
        metrics = train_epoch(model, loaders['train'], optimizer, criterion, device)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        training_seconds += seconds
        last_validation = evaluate_classifier(model, loaders['validation'], device, labels=list(range(10)))
        append_csv(out / 'epochs.csv', dict(epoch=epoch, **metrics,
                   validation_loss=last_validation['loss'], validation_accuracy=last_validation['accuracy'],
                   validation_f1_macro=last_validation['f1_macro'], train_seconds=seconds,
                   learning_rate=optimizer.param_groups[0]['lr']))
        scheduler.step()
        completed_epochs = epoch
        print(f'{out.name} epoch={epoch} train_s={seconds:.1f} val_acc={last_validation["accuracy"]:.4f}', flush=True)

    def observe(epoch, masks, flat, distances, jac, detected):
        nonlocal final_retention
        final_retention = float(flat.float().mean())
        append_csv(out / 'observations.csv', dict(completed_epochs=epoch,
                   requested_retention=retention, actual_retention=final_retention,
                   kept_channels=int(flat.sum()), total_channels=flat.numel(),
                   empty_layers=sum(int(m.sum()) == 0 for m in masks.values()),
                   hamming_distances=json.dumps(distances), jaccard_distances=json.dumps(jac),
                   detected=detected))

    tm, masks = detect_loop(model, detector, retention, max_epochs, train, observe)
    if masks is not None:
        torch.save(masks, out / 'stable_mask.pt')
    torch.cuda.synchronize()
    summary = dict(status='completed', seed=seed, retention=retention, detected=tm is not None,
                   detection_epoch=tm, completed_epochs=completed_epochs,
                   last_observed_epoch=tm if tm is not None else max_epochs - 1,
                   actual_retention=final_retention, training_seconds=training_seconds,
                   elapsed_seconds=time.perf_counter() - start,
                   initial_state_sha256=initial_digest.hexdigest(), validation=last_validation,
                   sparsification_applied=False)
    write_json(out / 'summary.json', summary)
    print(f'FINISHED {out.name} detected={tm is not None} tm={tm}', flush=True)
    del model, optimizer, scheduler, loaders
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = json.loads((ROOT / 'experiment_conditions.json').read_text(encoding='utf-8-sig'))
    config = yaml.safe_load((ROOT / 'source_snapshot/configs/default.yaml').read_text(encoding='utf-8'))
    jobs = [(r, s) for r in plan['retention_rates'] for s in plan['seeds']]
    assert len(jobs) == 170 and len(set(jobs)) == 170
    print(f'Plan: {len(jobs)} independent runs; retention 0.90..0.10; seeds 1..10', flush=True)
    if not args.execute:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the full experiment')
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    lock = results / 'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        write_json(results / 'environment.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(), python=sys.version, source_commit=plan['source_commit'],
                   deterministic_requested=False, data_root=str(args.data_root.resolve())))
        summaries = []
        for index, (retention, seed) in enumerate(jobs, 1):
            run_id = f'retention_{retention:.2f}_seed_{seed:02d}'
            out = results / run_id
            summary_path = out / 'summary.json'
            if summary_path.exists():
                summaries.append(json.loads(summary_path.read_text(encoding='utf-8')))
                continue
            if out.exists():
                out.rename(results / f'{run_id}_incomplete_{time.time_ns()}')
            out.mkdir()
            write_json(out / 'config.json', dict(base=config, retention=retention, seed=seed,
                       max_epochs=plan['max_epochs'], detector=plan['detector']))
            write_json(results / 'progress.json', dict(status='running', current_run=run_id,
                       completed=len(summaries), total=len(jobs)))
            print(f'START {index}/{len(jobs)} {run_id}', flush=True)
            summaries.append(run_one(out, config, retention, seed, args.data_root, plan['max_epochs']))
            write_json(results / 'summaries.json', summaries)
        write_json(results / 'progress.json', dict(status='completed', completed=len(summaries), total=len(jobs)))
    except BaseException as exc:
        write_json(results / 'failure.json', dict(type=type(exc).__name__, message=str(exc)))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
