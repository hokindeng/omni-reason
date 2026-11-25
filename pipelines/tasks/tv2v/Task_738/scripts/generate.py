import argparse,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import generate
p=argparse.ArgumentParser();p.add_argument('--num-samples',type=int);p.add_argument('--inventory',default=os.environ.get('TASK738_INVENTORY','source-inventory.json'));p.add_argument('--cache',default=os.environ.get('TASK738_CACHE','raw-cache'));p.add_argument('--output',default=os.environ.get('TASK738_OUTPUT','output'));p.add_argument('--ids',nargs='+');a=p.parse_args();generate(a.inventory,a.cache,a.output,a.num_samples,a.ids)
