"""Bounded idle protection only. No stage dispatch or status polling."""
from bind import *
import ctypes,select
d=json.load(open('round.json'))
assert d['round_id']==P.name=='20261230-061-bit-rank-v2' and d['hostname']==socket.gethostname()
assert sha('round.json')=='331484b2eadebe2f89ba8d9e408f109acc27bf8c2d36b28cf2f7c3e4204d7063'
sys.path.insert(0,str(P.parents[1]/'code'))
from qvla.infra.lifecycle import native_shutdown
lib=ctypes.CDLL(None)
fd=lib.inotify_init1(0)
assert fd>=0 and lib.inotify_add_watch(fd,os.fsencode(P),0x80|8)>=0
write('guard.json',dict(pid=os.getpid(),round=P.name,created=time.time(),idle_limit=1800))
while True:
    last=max(x.stat().st_mtime for x in P.glob('*.exit'))
    left=last+1800-time.time()
    if left<=0:
        assert cmd("nvidia-smi","--query-gpu=uuid","--format=csv,noheader")==d['gpu_uuid']
        if not cmd("nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"):
            if max(x.stat().st_mtime for x in P.glob('*.exit'))!=last:continue
            if not Path('STOP_NEW_GPU').exists():write('STOP_NEW_GPU',dict(reason='30 min idle',time=time.time()))
            write('idle-recovery.json',dict(last_exit=last,files=sorted(str(x) for x in P.glob('*.exit')),time=time.time()))
            os.sync()
            native_shutdown(P,d['hostname'],execute=True)
            break
        left=900
    if select.select([fd],[],[],left)[0]:os.read(fd,65536)
