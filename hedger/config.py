from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math


@dataclass(frozen=True)
class Config:
    steps: int = 20
    dt: float = 1 / 252
    spot: float = 100.0
    strike: float = 100.0
    rate: float = 0.0
    dividend: float = 0.0
    cost: float = 0.001
    multiplier: int = 100
    option_position: int = 1
    hidden: int = 32
    residual_limit: float = 0.35
    updates: int = 400
    batch_size: int = 512
    validation_paths: int = 4096
    test_paths: int = 10000
    learning_rate: float = 0.001
    eval_every: int = 20
    threads: int = 2

    def __post_init__(self):
        if self.option_position not in (-1, 1):
            raise ValueError('option_position must be +1 (long) or -1 (short)')
        for name in (
            'steps',
            'multiplier',
            'hidden',
            'batch_size',
            'validation_paths',
            'test_paths',
            'eval_every',
            'threads'
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if not isinstance(self.updates, int) or not 0 <= self.updates < 10000:
            raise ValueError('updates must be an integer in [0, 10000) for disjoint seed blocks')
        if min(self.batch_size, self.validation_paths, self.test_paths) < 2:
            raise ValueError('Path counts must be >= 2 for sample variance')
        for name in ('spot', 'strike', 'dt', 'learning_rate', 'residual_limit'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not math.isfinite(self.rate) or not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError('rate must be finite and cost finite/nonnegative')
        if self.dividend != 0:
            raise ValueError('Dividend cash flows are not modeled; use dividend=0')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n')
