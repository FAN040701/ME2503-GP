"""Local validation helper: measure fresh-process readiness and own its lifetime."""
import json,os,subprocess,sys,time,urllib.request
from pathlib import Path
d=Path(__file__).resolve().parents[1]
start=time.perf_counter()
p=subprocess.Popen([sys.executable,str(d/'app.py'),'--no-browser'],cwd=d,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
try:
    for _ in range(200):
        if p.poll() is not None:raise RuntimeError('Server stopped during startup')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8765/api/meta',timeout=.2) as r:meta=json.load(r)
            break
        except (OSError,ValueError):time.sleep(.05)
    else:raise RuntimeError('Server readiness timed out')
    result={'fresh_process_ready_seconds':time.perf_counter()-start,'device':meta['device'],'torch':meta['torch'],'measurement':'process start to ready metadata; OS file cache may be warm'}
    (d/'qa/startup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    p.wait()
except KeyboardInterrupt:pass
finally:
    p.terminate()
    p.wait(timeout=10)
