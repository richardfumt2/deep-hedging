"""Pathwise policy gradients for terminal P&L variance."""
from dataclasses import asdict
from pathlib import Path
import copy, json, random, time
import numpy as np
import pandas as pd
import torch
from .config import Config
from .market import simulate
from .policy import Actor
from .environment import rollout, variance_objective


def seed_everything(seed: int, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def train(config: Config, seed=0, kind='residual', train_regime='mixed', root='.'):
    seed_everything(seed, config.threads)
    root = Path(root)
    (root / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (root / 'results').mkdir(parents=True, exist_ok=True)
    model = Actor(config, kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    # Use the same mixed validation paths for every design, including GBM-only training.
    validation = simulate(config, config.validation_paths, 700001, 'mixed')
    scale = config.spot * config.multiplier
    tag = f'{kind}_{train_regime}_seed{seed}'
    history = []
    best = float('inf')
    best_state = None
    best_step = -1
    start = time.monotonic()
    for update in range(config.updates + 1):
        loss_value = float('nan')
        if update:
            model.train()
            batch = simulate(config, config.batch_size, 100000 + seed * 10000 + update, train_regime)
            outcome = rollout(model, config, batch)
            loss = variance_objective(outcome.pnl, scale)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training loss at update {update}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradnorm):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
            loss_value = loss.item() * scale ** 2
        if update % config.eval_every == 0 or update == config.updates:
            model.eval()
            with torch.no_grad():
                out = rollout(model, config, validation)
                val = out.pnl.var(unbiased=True).item()
            if val < best:
                best = val
                best_state = copy.deepcopy(model.state_dict())
                best_step = update
            history.append({
                'update': update,
                'training_variance': loss_value,
                'validation_variance': val,
                'validation_mean': out.pnl.mean().item(),
                'best_validation_variance': best
            })
    model.load_state_dict(best_state)
    payload = {
        'state_dict': best_state,
        'config': asdict(config),
        'seed': seed,
        'kind': kind,
        'train_regime': train_regime,
        'validation_seed': 700001,
        'best_step': best_step,
        'best_validation_variance': best,
        'training_seconds': time.monotonic() - start,
        'algorithm': 'pathwise episodic policy gradient; unbiased terminal sample variance',
        'training_data': 'SYNTHETIC; generic underlying, not calibrated to any traded asset'
    }
    torch.save(payload, root / 'checkpoints' / (tag + '.pt'))
    pd.DataFrame(history).to_csv(root / 'results' / (tag + '_history.csv'), index=False)
    print(
        f"{tag}: best step={best_step}, validation variance={best:.3f}, elapsed={payload['training_seconds']:.1f}s",
        flush=True
    )
    return (model, payload)


def load_actor(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = Config(**checkpoint['config'])
    actor = Actor(config, checkpoint['kind'])
    actor.load_state_dict(checkpoint['state_dict'])
    actor.eval()
    return (actor, config, checkpoint)
