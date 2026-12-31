"""Safety only. No experiment scheduling."""
from bind_v3 import *
d=json.load(open('round.json'))
assert d['hostname']==socket.gethostname() and d['round_id']==P.name=='20261231-061-bit-rank-v3'
assert sha('round.json')=='f7f250215f1448164f6b77678e9d75fec6bc7f3cf453a575c29f5e8814b51e1a'
sys.path.insert(0,str(P.parents[1]/'code'))
from qvla.infra.lifecycle import native_shutdown
write('guard.json',dict(pid=os.getpid(),round=P.name,created=time.time(),idle_limit=1800))
def idle():
    gpu=cmd("nvidia-smi","--query-gpu=uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits").split(',')
    if gpu[0]!=d['gpu_uuid'] or int(gpu[1])>64 or int(gpu[2])!=0:return False
    if cmd("nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"):return False
    for f in P.glob('*.pid.json'):
        if not (P/(f.name[:-9]+'.exit')).exists():return False
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        if int(f.parent.name)==os.getpid():continue
        try:
            if str(P).encode() in f.read_bytes():return False
        except (FileNotFoundError,ProcessLookupError):pass
    return True
since=None
while True:
    try:
        now=time.monotonic()
        if not idle():since=None
        elif since is None:since=now
        elif now-since>=1800 and idle():
            if not Path('STOP_NEW_GPU').exists():write('STOP_NEW_GPU',dict(reason='confirmed 30 min idle',time=time.time()))
            write('idle-recovery.json',dict(files=sorted(str(x) for x in P.glob('*.exit')),time=time.time()))
            os.sync()
            native_shutdown(P,d['hostname'],execute=True)
            break
    except Exception as e:
        since=None
        print(time.time(),type(e).__name__,flush=True)
    time.sleep(60)
