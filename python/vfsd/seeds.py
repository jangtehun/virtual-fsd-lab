"""시드 범위 (기존 instrument.mjs SEED_RANGES와 같음). 학습은 train 범위에서 val·monitor·eval을 뺀 시드만."""
SEED_RANGES = {'train': (1, 800000), 'val': (500000, 500019), 'monitor': (850000, 850009), 'eval': (900000, 900049)}


def is_train_seed(s):
    a, b = SEED_RANGES['train']
    if not (a <= s <= b):
        return False
    return not any(lo <= s <= hi for k, (lo, hi) in SEED_RANGES.items() if k != 'train')


class TrainSeedSampler:
    def __init__(self, rng):
        self.rng, self.used = rng, []

    def __call__(self):
        while True:
            s = int(self.rng.integers(SEED_RANGES['train'][0], SEED_RANGES['train'][1] + 1))
            if is_train_seed(s):
                self.used.append(s)
                return s
