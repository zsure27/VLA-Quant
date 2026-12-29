"""Single idle deadline for this bounded download/preparation window. Never dispatch work."""
import os,time,sys,subprocess,socket,json,hashlib,signal
from pathlib import Path
P=Path(__file__).resolve().parent
d=json.loads((P/'round.json').read_text())
assert hashlib.sha256((P/'round.json').read_bytes()).hexdigest()=='80ffa271ef590ee0cb17a7665140a0671ab55953e41b91103286258ccd07c868'
assert socket.gethostname()==d['hostname'] and P.name==d['round_id']
sys.path.insert(0,str(P.parents[1]/'code'))
from qvla.infra.lifecycle import native_shutdown
def check():
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    assert gpu==d['gpu_uuid']
    return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
def save(f,**data):
    with (P/f).open('x') as a:json.dump(dict(time=time.time(),**data),a)
def main():
    assert not check()
    dry=P/'dryrun-idle'
    dry.mkdir()
    native_shutdown(dry,d['hostname'],execute=False)
    mark=(P/'branch01.exit').stat().st_mtime
    end=mark+1800
    save('idle-bound.json',idle_since=mark,deadline=end,pid=os.getpid())
    time.sleep(max(0,end-time.time()))
    # A subsequent launch owns a separate deadline and must explicitly supersede this one.
    if (P/'idle-superseded.json').exists() or check():
        save('idle-skip.json',reason='superseded or GPU busy')
        return
    if any(f.stat().st_mtime>mark for f in P.glob('*.exit')):
        save('idle-skip.json',reason='newer work')
        return
    save('STOP_NEW_GPU',reason='idle 30m',deadline=end)
    p=Path('/proc/1532')
    if p.exists() and (p/'cwd').resolve()==P and b'ranged.py' in (p/'cmdline').read_bytes().split(b'\0') and os.getpgid(1532)==1532:
        os.killpg(1532,signal.SIGTERM)
        time.sleep(12)
    save('idle-recovery.json',artifacts={f.name:f.stat().st_size for f in (P/'spatial').iterdir()},scope='Preserve partial .aria2 files and all SHAs, resume on new authorization only')
    os.sync()
    assert not check()
    native_shutdown(P,d['hostname'],execute=True)
if __name__=='__main__':main()