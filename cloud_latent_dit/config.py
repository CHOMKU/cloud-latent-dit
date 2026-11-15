from dataclasses import dataclass, asdict, fields
from pathlib import Path
import json


@dataclass(frozen=True)
class Config:
    raw_root: str = 'data/raw'
    run_root: str = 'runs/latent_dit'
    cache_root: str = 'cache'
    context_pixels: int = 320
    target_pixels: int = 128
    output_pixels: int = 64
    history_frames: int = 8
    history_hours: float = 4.
    max_age_minutes: float = 90.
    latency_minutes: float = 5.
    leads: int = 20
    step_minutes: int = 15
    scan_mid_minutes: float = 13.5
    target_tolerance_minutes: float = 2.
    coarse_pixels: int = 128
    latent_channels: int = 8
    downsample: int = 4
    width: int = 192
    depth: int = 8
    heads: int = 6
    patch_size: int = 2
    attention_window: int = 8
    seed: int = 42
    cache_max_bytes: int = 24 * 1024**3
    cache_reserve_bytes: int = 20_000_000_000
    output_max_bytes: int = 2 * 1024**3
    output_reserve_bytes: int = 8_000_000_000
    microbatch: int = 1
    accumulation: int = 8
    vae_learning_rate: float = 3e-4
    dit_learning_rate: float = 1e-4
    vae_max_updates: int = 20000
    dit_max_updates: int = 30000
    validation_every: int = 500
    patience: int = 8
    use_flow: bool = True
    use_background: bool = True
    contrastive_weight: float = .01
    sampling: str = 'regional'
    strict_partitions: bool = True
    site_lat: float = 20.712378608982
    site_lon: float = 83.2267268089785

    def __post_init__(self):
        if not 0 < self.output_pixels <= self.target_pixels <= self.context_pixels:
            raise ValueError('Invalid context/target/output sizes')
        if self.target_pixels % (self.downsample*self.patch_size):
            raise ValueError('Target must be divisible by latent and patch strides')
        if self.width % self.heads or self.leads != 20 or self.step_minutes != 15:
            raise ValueError('Invalid attention or forecast contract')
        if self.downsample != 4 or self.latent_channels != 8:
            raise ValueError('This representation contract uses fourfold compression and eight latent channels')
        if self.history_frames < 2 or self.latency_minutes < 0 or self.accumulation < 1:
            raise ValueError('Invalid history/latency/accumulation')
        if self.sampling not in ('regional','site'):
            raise ValueError('sampling must be regional or site')

    def to_dict(self): return asdict(self)

    @classmethod
    def load(cls, path):
        values=json.loads(Path(path).read_text(encoding='utf-8'))
        unknown=set(values)-{f.name for f in fields(cls)}
        if unknown: raise ValueError('Unknown configuration keys: '+str(sorted(unknown)))
        return cls(**values)
