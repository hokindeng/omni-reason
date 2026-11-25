import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
from word_timing import parse_alignment, active_word
from generate import build_command

def test_parse_and_active():
    words=parse_alignment("0 10 BIN\n10 25 BLUE\n",75)
    assert active_word(words,0)=="BIN" and active_word(words,9)=="BIN"
    assert active_word(words,10)=="BLUE" and active_word(words,25)==""

def test_reject_overlap():
    try: parse_alignment("0 10 A\n9 20 B\n",75)
    except ValueError: return
    assert False

def test_pure_visual_command():
    c=build_command("in.mpg","out.mp4",parse_alignment("0 10 BIN\n10 25 BLUE\n",75))
    assert "-an" in c and "-map_metadata" in c
    assert "transcript" not in " ".join(c).lower()
    rendered=" ".join(c)
    assert "text='BIN'" in rendered
    assert "text='BIN BLUE'" in rendered
    assert "fontsize=28" in rendered
    assert "between(n,0,9)" in rendered
    assert "between(n,10,24)" in rendered
