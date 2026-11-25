"""Publish completed sampling steps at most once a second, rank zero only."""
import json
import time


def write_progress(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


class ReportingModel:
    def __init__(self,model,path,steps,forwards_per_step,synchronize):
        self.model=model;self.path=path;self.steps=steps;self.calls_per_step=forwards_per_step
        self.synchronize=synchronize;self.calls=0;self.last=time.monotonic()

    def __call__(self,*args,**kwargs):
        result=self.model(*args,**kwargs);self.calls+=1
        if self.calls%self.calls_per_step==0:
            step=self.calls//self.calls_per_step
            if step==self.steps or time.monotonic()-self.last>=1:
                self.synchronize()
                write_progress(self.path,{'phase':'generating','step':step,'total':self.steps})
                self.last=time.monotonic()
        return result
