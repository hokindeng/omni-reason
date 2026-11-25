"""One tensor-at-a-time access to single-file or indexed component weights."""
from pathlib import Path
import json
from contextlib import ExitStack
from safetensors import safe_open as open_file


def transformer_weights(assets):
    root=Path(assets)/'transformer'
    index=root/'diffusion_pytorch_model.safetensors.index.json'
    return index if index.is_file() else root/'diffusion_pytorch_model.safetensors'


class safe_open:
    """Keep the original sharded loader's tensor API without merging HF files."""
    def __init__(self,path,framework='pt',device='cpu'):
        self.path=Path(path).resolve()
        self.framework,self.device=framework,device
        self.stack=ExitStack();self.handles={}

    def __enter__(self):
        try:
            if self.path.name.endswith('.index.json'):
                index=json.loads(self.path.read_text())
                self.mapping=index['weight_map']
                if not isinstance(self.mapping,dict) or not self.mapping:
                    raise ValueError('Empty or invalid weight index')
                for name in set(self.mapping.values()):
                    if not isinstance(name,str) or Path(name).name!=name or not name.endswith('.safetensors'):
                        raise ValueError('Unsafe weight shard path')
                    self.handles[name]=self.stack.enter_context(open_file(self.path.parent/name,framework=self.framework,device=self.device))
                for key,name in self.mapping.items():
                    if key not in self.handles[name].keys():raise ValueError('Weight index entry missing from shard: '+key)
            else:
                handle=self.stack.enter_context(open_file(self.path,framework=self.framework,device=self.device))
                self.handles[self.path.name]=handle
                self.mapping={key:self.path.name for key in handle.keys()}
            return self
        except BaseException:
            self.stack.close()
            raise

    def keys(self):return self.mapping.keys()
    def get_tensor(self,key):return self.handles[self.mapping[key]].get_tensor(key)
    def get_slice(self,key):return self.handles[self.mapping[key]].get_slice(key)
    def __exit__(self,*args):return self.stack.__exit__(*args)
