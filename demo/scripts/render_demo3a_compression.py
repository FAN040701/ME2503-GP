"""Render the 16s compression film; start python app.py first."""
import os,subprocess
from pathlib import Path
import imageio_ffmpeg
os.environ.setdefault('FFMPEG',imageio_ffmpeg.get_ffmpeg_exe())
subprocess.run(['node',str(Path(__file__).with_name('render_videos.cjs')),'compression'],check=True)
