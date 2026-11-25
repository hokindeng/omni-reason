from dataclasses import replace
from pathlib import Path
import subprocess
import pytest
from src.pipeline.video import decoded_frame_md5, probe_video, render_segment

def source_video(path, width, height, rate):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc=size={width}x{height}:rate={rate}", "-frames:v", "10",
                    "-c:v", "libvpx-vp9", "-lossless", "1", "-pix_fmt", "yuv420p", str(path)], check=True)

@pytest.mark.parametrize("width,height", [(95,63),(95,64),(96,63),(96,64)])
@pytest.mark.parametrize("rate", ["12", "15/2"])
def test_native_pixels_and_timing_are_exact(tmp_path, width, height, rate):
    source=tmp_path/"source.webm"; target=tmp_path/"target.mp4"
    source_video(source,width,height,rate); before=probe_video(source)
    after=render_segment(source,target,start_frame=2,end_frame=8,source_probe=before)
    assert after.num_frames==6 and after.fps_fraction==before.fps_fraction
    assert (after.width,after.height)==(width+width%2,height+height%2)
    assert decoded_frame_md5(source,start_frame=2,end_frame=8)==decoded_frame_md5(target,crop_width=width,crop_height=height)

def test_short_source_fails_closed(tmp_path):
    source=tmp_path/"source.webm"; source_video(source,95,63,"12")
    stale_probe=replace(probe_video(source),num_frames=20)
    with pytest.raises(ValueError,match="source ended before"):
        render_segment(source,tmp_path/"target.mp4",start_frame=1,end_frame=15,source_probe=stale_probe)
