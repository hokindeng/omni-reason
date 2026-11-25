"""GRID pure-visual deterministic renderer. Requires ffmpeg on execution host."""
import argparse, json, subprocess
from pathlib import Path
from word_timing import parse_alignment

PROMPT="Add cumulative word-timed subtitles to the speaker video: append each new word at its aligned time, keep all previously shown words visible, and clear the full subtitle only when the utterance ends. Preserve the original speaker video."

def build_command(src, dst, words, fps=25):
    # Each prefix remains visible until the next aligned word starts; the final
    # prefix remains through the utterance's last word. This is deterministic,
    # keeps prior words visible, and -an enforces pure visual V2V output.
    filters=[]
    for index, w in enumerate(words):
        txt=" ".join(item.text for item in words[:index + 1]).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        stop = words[index + 1].start - 1 if index + 1 < len(words) else words[-1].end - 1
        filters.append(f"drawtext=text='{txt}':fontsize=28:x=(w-text_w)/2:y=h-3*text_h:enable='between(n,{w.start},{stop})':fontcolor=white:box=1:boxcolor=black@0.65")
    return ["ffmpeg","-hide_banner","-loglevel","error","-i",str(src),"-vf",",".join(filters),"-an","-map_metadata","-1","-c:v","libx264","-pix_fmt","yuv420p","-r",str(fps),"-y",str(dst)]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--alignment",required=True); ap.add_argument("--output",required=True); ap.add_argument("--frames",type=int,default=75); ap.add_argument("--dry-run",action="store_true")
    a=ap.parse_args(); words=parse_alignment(Path(a.alignment).read_text(encoding="utf-8"),a.frames); cmd=build_command(a.input,a.output,words)
    if a.dry_run: print(json.dumps({"prompt":PROMPT,"words":[w.__dict__ for w in words],"command":cmd},sort_keys=True)); return
    subprocess.run(cmd,check=True)

if __name__ == "__main__": main()
