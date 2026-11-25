"""Fixed, deterministic H.264 rendering matching the accepted preview."""
import subprocess
from .config import FPS

def encode_video(path, frames):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "bgr24",
           "-video_size", "1100x700", "-framerate", str(FPS), "-i", "pipe:0", "-an",
           "-c:v", "libx264", "-threads", "2", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        err = proc.stderr.read()
        rc = proc.wait()
        if rc:
            raise RuntimeError(err.decode())
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
