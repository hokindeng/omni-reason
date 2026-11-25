"""Stable sorting within configurable global batches, with H sampler ordering."""
from array import array
import mmap
from pathlib import Path
import sys
from .common import read, sha, write_json


def arrange(draw, lengths, global_batch, dp=1, micro=1):
    if global_batch < 1 or len(draw) % global_batch:
        raise ValueError('Draw count must be divisible by global batch')
    assigned, slots = array('I'), array('I')
    for start in range(0, len(draw), global_batch):
        order = sorted(range(global_batch), key=lambda j:lengths[draw[start+j]])
        # Assign adjacent sorted rows to each rank's microbatch, then interleave
        # them in the global dp-strided representation used by H's sampler.
        order = [order[wave+rank*micro+j]
                 for wave in range(0,global_batch,dp*micro)
                 for j in range(micro) for rank in range(dp)]
        assigned.extend(draw[start+j] for j in order)
        slots.extend(order)
    return assigned, slots


def create_plan(folder, draw, lengths, *, dp, micro, accum, seed, epoch_samples,
                manifest_sha256, sort=True, sampling_weights=None):
    if sys.byteorder != 'little' or min(dp,micro,accum,epoch_samples) < 1:
        raise ValueError('Positive dimensions and a little-endian host are required')
    batch = dp*micro*accum
    if epoch_samples % batch or len(draw) % epoch_samples:
        raise ValueError('Epochs must contain whole global batches; provide complete epochs')
    if not draw or any(i >= len(lengths) or lengths[i] < 1 for i in draw):
        raise ValueError('Every drawn row needs a positive packed length')
    assigned, slots = arrange(draw, lengths, batch,dp,micro) if sort else (
        array('I',draw),array('I',(i % batch for i in range(len(draw)))))
    for start in range(0,len(assigned),dp*micro):
        for rank in range(dp):
            if len({lengths[assigned[start+rank+j*dp]] for j in range(micro)}) != 1:
                raise ValueError('H collate requires one packed length per local microbatch; '
                    'use a single data.pad_to bucket, compatible draws, or micro=1 with more accumulation')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, values in [('original.u32',draw),('assigned.u32',assigned),
                         ('source-slots.u32',slots),('lengths.u32',lengths)]:
        path = folder/name
        with path.open('xb') as stream:
            array('I',values).tofile(stream)
        files[name] = dict(bytes=path.stat().st_size,sha256=sha(path))
    # Audit every step, including duplicate draws; sorting cannot change its mix.
    for start in range(0,len(draw),batch):
        if sorted(draw[start:start+batch]) != sorted(assigned[start:start+batch]):
            raise ValueError('Within-step draw multiset changed')
    write_json(folder/'plan.json',dict(schema='within-step-allocation-v2',
        dp=dp,micro=micro,accum=accum,global_batch=batch,seed=seed,
        epoch_samples=epoch_samples,draws=len(draw),row_count=len(lengths),sort=sort,
        sampling_weights=sampling_weights,
        manifest_sha256=manifest_sha256,files=files))
    return Plan(folder)


class Plan:
    def __init__(self, folder):
        self.folder = Path(folder); self.proof = read(self.folder/'plan.json')
        if self.proof['schema'] != 'within-step-allocation-v2' or sys.byteorder != 'little':
            raise ValueError('Allocation schema/endianness mismatch')
        if self.proof['global_batch']!=self.proof['dp']*self.proof['micro']*self.proof['accum']:
            raise ValueError('Allocation global batch does not match its topology')
        self.maps = []
        for name, attr in [('assigned','assigned'),('source-slots','slots'),
                           ('lengths','lengths'),('original','original')]:
            path = self.folder/(name+'.u32'); expected = self.proof['files'][path.name]
            if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
                raise ValueError('Allocation content changed: '+str(path))
            with path.open('rb') as stream:
                mapped = mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ)
            self.maps.append(mapped); setattr(self,attr,memoryview(mapped).cast('I'))
        self.identity = dict(schema=self.proof['schema'],sha256=sha(self.folder/'plan.json'))
        if len(self.assigned)!=self.proof['draws'] or len(self.original)!=len(self.assigned) or len(self.slots)!=len(self.assigned) or len(self.lengths)!=self.proof['row_count']:
            raise ValueError('Allocation array lengths differ from its manifest')

    def source_position(self, position):
        batch = self.proof['global_batch']
        return position-position % batch+self.slots[position]

    def close(self):
        for name in ('assigned','slots','lengths','original'):
            getattr(self,name).release()
        for mapped in self.maps:
            mapped.close()


class PlannedSampler:
    def __init__(self, plan, rank):
        self.plan = plan
        self.world_size = plan.proof['dp']; self.rank = rank
        self.num_samples = self.epoch_len = plan.proof['epoch_samples']
        self.seed = plan.proof['seed']; self.epoch = self.cursor = 0
        if not 0 <= rank < self.world_size:
            raise ValueError('DP rank outside allocation topology')

    def __iter__(self):
        # Same dp-stride as H. DataLoader groups micro consecutive indices per rank.
        offset = self.epoch*self.epoch_len
        if offset+self.cursor >= len(self.plan.assigned):
            raise RuntimeError('Allocation exhausted; prepare more complete epochs')
        for position in range(offset+self.cursor+self.rank,offset+self.epoch_len,self.world_size):
            yield int(self.plan.assigned[position])

    def __len__(self):
        return (self.epoch_len-self.cursor)//self.world_size

    def step(self, n):
        self.epoch += (self.cursor+n)//self.epoch_len
        self.cursor = (self.cursor+n) % self.epoch_len

    def set_epoch(self, epoch):
        self.epoch, self.cursor = epoch, 0

    def state_dict(self):
        return dict(seed=self.seed,epoch=self.epoch,cursor=self.cursor,
                    num_samples=self.num_samples,world_size=self.world_size)

    def load_state_dict(self, state):
        if any(state[k] != getattr(self,k) for k in ('seed','num_samples','world_size')):
            raise ValueError('Sampler identity drift')
        if not 0 <= state['cursor'] < self.epoch_len or state['cursor'] % self.world_size:
            raise ValueError('Invalid sampler cursor')
        self.epoch,self.cursor = state['epoch'],state['cursor']


def stable_stream(batches):
    """DataLoader iterator seeds never consume the model's CPU RNG on resume."""
    import torch
    while True:
        sampler = getattr(batches,'sampler',None)
        epoch = getattr(sampler,'epoch',0)
        with torch.random.fork_rng(devices=[]):
            iterator = iter(batches)
        yield from iterator
        if not hasattr(sampler,'set_epoch'):
            return
        # H sampler.step already wraps at epoch end; do not increment twice.
        if sampler.epoch == epoch:
            sampler.set_epoch(epoch+1)

