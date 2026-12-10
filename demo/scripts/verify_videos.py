"""Decode every frame and inspect stream/MP4 container properties."""
import json,re,struct,subprocess
from pathlib import Path
import imageio_ffmpeg
d=Path(__file__).resolve().parents[1]; ff=imageio_ffmpeg.get_ffmpeg_exe();out={}
for path in sorted((d/'videos').glob('*.mp4')):
    info=subprocess.run([ff,'-hide_banner','-i',str(path)],capture_output=True,text=True,encoding='utf8',errors='replace').stderr
    decode=subprocess.run([ff,'-hide_banner','-loglevel','error','-i',str(path),'-f','null','-'],capture_output=True,text=True)
    assert decode.returncode==0 and not decode.stderr,(path.name,decode.stderr)
    assert 'h264' in info and 'yuv420p' in info and 'Audio:' not in info,info
    data=path.read_bytes();atoms=[];pos=0
    while pos+8<=len(data):
        size,kind=struct.unpack('>I4s',data[pos:pos+8]);atoms.append(kind.decode('ascii'))
        if size==1:size=struct.unpack('>Q',data[pos+8:pos+16])[0]
        if not size:break
        pos+=size
    assert atoms.index('moov')<atoms.index('mdat')
    stream=next(x.strip() for x in info.splitlines() if 'Video:' in x)
    duration=re.search(r'Duration: ([0-9:.]+)',info)[1]
    out[path.name]={'duration':duration,'stream':stream,'decoded_all_frames':True,'faststart':True,'bytes':path.stat().st_size}
(d/'qa/video_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
