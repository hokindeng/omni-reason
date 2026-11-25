import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline.selection import build_selection
from src.pipeline.identity import write_json_create_only
p=argparse.ArgumentParser()
p.add_argument("--census",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
r=build_selection(json.loads(a.census.read_text()))
write_json_create_only(a.output,r)
print(json.dumps({"sample_count":r["sample_count"],"selection_digest":r["selection_digest"]}))
