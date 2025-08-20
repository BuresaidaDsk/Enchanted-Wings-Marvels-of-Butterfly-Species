from pathlib import Path
from collections import defaultdict

root = Path('data')
for split in ['train','val','test']:
    d = root / split
    assert d.exists(), f"Missing split: {d}"
    counts = defaultdict(int)
    for cls in sorted([p for p in d.iterdir() if p.is_dir()]):
        n = len(list(cls.glob('*.*')))
        counts[cls.name] = n
    print(f"[{split}] classes={len(counts)} images={sum(counts.values())}")
