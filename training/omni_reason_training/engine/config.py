"""Runtime controls; model, data, optimizer and loss options remain in the training YAML."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class Checkpoint:
    full_every: int = 0
    weights_every: int = 0
    final_full: bool = True
    full_includes_weights: bool = True
    writers_per_wave: int = 8
    min_free_bytes: int = 0


@dataclass(frozen=True)
class Diagnostics:
    same_batch_first: int = 0
    same_batch_every: int = 0
    adam_audit_first: int = 0
    paired_loss_first: int = 0
    paired_loss_every: int = 0
    probe_sets: list[dict] = field(default_factory=list)
    projection_every: int = 1
    dimensions: int = 4096
    projection_seed: int = 4713
    group_every_updates: int = 500
    group_at_start: bool = True
    group_at_end: bool = True
    terminal_capture_attempts: int = 50
    probe_seed: int = 4729
    groups: dict[str, list[list[int]]] = field(default_factory=dict)
    # A group is a list of GLOBAL microbatches, each containing dp * micro rows.
    drift_every: int = 50
    drift_tolerance: float = 1e-5
    drift_parameters: list[str] = field(default_factory=lambda: [
        'patchify_proj.weight','proj_out.weight','structural.role_embed.weight',
        'structural.modality_embed.weight','adaln.emb.mlp.2.bias','prompt_adaln.emb.mlp.2.bias'])


@dataclass(frozen=True)
class Cache:
    enabled: bool = False
    root: str | None = None
    max_bytes: int = 192*2**30
    min_free_bytes: int = 220*2**30
    connector_metadata: str | None = None
    bucket: str | None = None
    region: str | None = None
    connector_entries: int = 32
    context_tokens: int = 1024
    context_width: int = 4096


@dataclass(frozen=True)
class Safety:
    heartbeat_path: str | None = None
    heartbeat_timeout: float = 300
    max_wall_seconds: float = 0
    disk_stop_bytes: int = 0
    rolling_spike_window: int = 500
    max_spikes_in_window: int | None = None
    max_consecutive_spikes: int | None = None
    stop_on_nonfinite_gradient: bool = True


@dataclass(frozen=True)
class RuntimeConfig:
    schema: str = 'training-baseline-v1'
    prepared_manifest: str | None = None
    allocation: str | None = None
    # A supplied plan is authoritative and immutable for the whole run.
    checkpoint: Checkpoint = field(default_factory=Checkpoint)
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    cache: Cache = field(default_factory=Cache)
    safety: Safety = field(default_factory=Safety)
    tp_replica_sync: bool = True
    selective_fsdp_pack: bool = True
    empty_prompt: str | None = None
    loss_nonfinite: str = 'error'
    scheduler: str = 'native'
    min_lr_ratio: float = 0.0
    warmup_start_ratio: float | None = None
    cosine_decay_start: int | None = None
    sigma_target_lengths: str = 'native'
    num_threads: int = 1

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text(encoding='utf-8'))
        for key, kind in [('checkpoint',Checkpoint),('diagnostics',Diagnostics),('cache',Cache),('safety',Safety)]:
            if key in raw:
                raw[key] = kind(**raw[key])
        result = cls(**raw)
        result.validate()
        return result

    def validate(self):
        if self.prepared_manifest or self.cache.enabled or self.cache.connector_metadata:
            raise ValueError('Use the local encoded manifest; historical cloud cache adapters are not supported')
        if self.schema != 'training-baseline-v1':
            raise ValueError('Unsupported runtime schema')
        if self.loss_nonfinite not in ('error', 'retry'):
            raise ValueError('loss_nonfinite must be error or retry')
        if self.allocation and self.loss_nonfinite != 'error':
            raise ValueError('A finite allocation plan cannot consume extra retry draws')
        if self.scheduler not in ('native', 'floor_cosine') or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError('Invalid scheduler/floor ratio')
        if self.cosine_decay_start is not None and (self.scheduler != 'floor_cosine' or type(self.cosine_decay_start) is not int or self.cosine_decay_start < 0):
            raise ValueError('Cosine decay anchor requires floor_cosine and a nonnegative integer')
        if self.warmup_start_ratio is not None and not 0 <= self.warmup_start_ratio <= 1:
            raise ValueError('Invalid warmup start ratio')
        if self.sigma_target_lengths not in ('native','per_sample_fp32'):
            raise ValueError('sigma_target_lengths must be native or per_sample_fp32')
        for value in (self.checkpoint.full_every, self.checkpoint.weights_every,
                      self.diagnostics.projection_every, self.diagnostics.group_every_updates,
                      self.diagnostics.drift_every,self.diagnostics.terminal_capture_attempts):
            if type(value) is not int or value < 0:
                raise ValueError('Cadences must be nonnegative integers (0 disables)')
        for value in (self.diagnostics.same_batch_first,self.diagnostics.same_batch_every,
                      self.diagnostics.adam_audit_first,self.diagnostics.paired_loss_first,
                      self.diagnostics.paired_loss_every):
            if type(value) is not int or value < 0:
                raise ValueError('Diagnostic cadences must be nonnegative integers')
        for value in (self.checkpoint.writers_per_wave,self.diagnostics.dimensions,self.num_threads):
            if type(value) is not int or value < 1:
                raise ValueError('Writer count, projection dimensions and threads must be positive')
        if self.cache.enabled and not self.cache.root:
            raise ValueError('cache.root is required')
        if min(self.cache.connector_entries,self.cache.context_tokens,self.cache.context_width)<1:
            raise ValueError('Connector cache size and tensor dimensions must be positive')
        if min(self.cache.max_bytes,self.cache.min_free_bytes,self.checkpoint.min_free_bytes,
               self.safety.disk_stop_bytes,self.safety.max_wall_seconds)<0 or self.safety.heartbeat_timeout<=0:
            raise ValueError('Invalid disk reserve or safety timeout')
        if self.cache.connector_metadata and not (self.cache.enabled and self.cache.bucket and self.cache.region):
            raise ValueError('Connector cache needs enabled cache, bucket and region')
        if self.safety.disk_stop_bytes and self.safety.disk_stop_bytes<=self.checkpoint.min_free_bytes:
            raise ValueError('disk_stop_bytes must exceed checkpoint.min_free_bytes to leave room for saving')
        if self.safety.rolling_spike_window<1 or any(v is not None and v<1 for v in
                (self.safety.max_spikes_in_window,self.safety.max_consecutive_spikes)):
            raise ValueError('Spike safety windows and thresholds must be positive')
        for name, batches in self.diagnostics.groups.items():
            if not name or not batches or any(not b or any(type(i) is not int or i < 0 for i in b) for b in batches):
                raise ValueError('Probe groups require named, nonempty batches of row indices')

    def asdict(self):
        return asdict(self)


def floor_cosine(step, warmup, total, floor, warmup_start=None, decay_start=None):
    import math
    if decay_start is not None:
        if total <= decay_start:
            raise ValueError("Cosine decay anchor must precede the training endpoint")
        step = max(0, step-decay_start)
        total -= decay_start
        warmup = 0
    if step < warmup:
        start = floor if warmup_start is None else warmup_start
        return start+(1-start)*step/max(1,warmup-1)
    phase = min(1., (step-warmup)/max(1,total-1-warmup))
    return floor+(1-floor)*.5*(1+math.cos(math.pi*phase))

