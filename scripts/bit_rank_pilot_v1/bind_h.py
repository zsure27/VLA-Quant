import os,sys,socket,shutil,subprocess,json,hashlib,time
from pathlib import Path
P=Path.cwd(); S=Path(os.environ["R"])/"sources"
def write(name,d):
 with open(name,"x") as f: json.dump(d,f,indent=2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cmd(*args):return subprocess.check_output(args,text=True).strip()
def start(name,program,args,gate,quota):
 d=json.load(open('round.json'))
 assert d["hostname"]==socket.gethostname() and d["round_id"]==P.name
 assert shutil.disk_usage(P).free>12*2**30
 assert cmd("nvidia-smi","--query-gpu=uuid","--format=csv,noheader")==d['gpu_uuid']
 assert not cmd("nvidia-smi","--query-compute-apps=pid","--format=csv,noheader")
 assert not Path('STOP_NEW_GPU').exists() and quota["windowDurationMins"]==300 and quota["usedPercent"]<85 and quota["resetsAt"]>time.time() and abs(time.time()-quota['time'])<240
 sys.path.insert(0,str(Path(os.environ['R'])/'code'))
 from qvla.infra.plan import verify_plan
 from qvla.infra.common import canonical
 repo=Path(sys.path[0])
 scope={"id":name,"quantizers":["awq"],"strategies":["response_svd_lora"],"verified_suites":["libero_spatial"],"gate_files":[{"path":str(P/gate),"expected_gate":json.load(open(gate))["gate"],"sha256":sha(gate)}],"training_argv":["{python}",str(P/program)]+args+["{run_dir}"],"evaluation_argv":["{python}",str(P/program),"audit","{run_dir}"]+args}
 cfg=dict(schema_version=1,task=dict(id="bit-rank-pilot-v1",name_zh="权重升位与低秩补偿的状态选择实验",started_at="2026-12-15T15:19:00+08:00",hypothesis=d["stage0"] if name.startswith("kernel") else "W4 language W2 vision rank 8 training and artifact audit",changed_variable="bit and rank"),model=dict(checkpoint=str(P/"spatial"),identity_sha256="b909ec7ebc9d41890a7b956118763af4a78e408ba7a39106d2be4b3109918340"),quantization=dict(method="awq",weight_bits=4,vision_weight_bits=2,activation_bits=16,paths=d["paths"]),finetuning=dict(method="response_svd_lora",train=True,rank=8),evaluation=dict(suites=[dict(name="libero_spatial",role="development",reset_offset=5,resets_per_task=1)],scope="preflight only; no reset executed"),control=dict(heartbeat_seconds=900,stop_expansion_remaining_percent=15,close_remaining_percent=10,shutdown_provider="autodl_native",git_sync_argv=["git","status"],backup_argv=["sha256sum","round.json"],controller="external Codex handles actual closure once per round"),binding=scope)
 write(name+'.json',cfg)
 out=P/name
 subprocess.run([sys.executable,"-m","qvla.infra","plan",str(P/(name+'.json')),"--run-dir",str(out),"--output",str(P/(name+'.plan'))],cwd=repo,check=True,stdout=subprocess.DEVNULL)
 plan=json.load(open(name+'.plan'));verify_plan(plan)
 assert len(plan["stages"])==2 and not out.exists()
 argv=plan["stages"][0]["argv"]
 audit=plan["stages"][1]["argv"]
 assert audit==[sys.executable,str(P/program),"audit",str(out)]+args
 auth=dict(hostname=socket.gethostname(),gpu=d["gpu_uuid"],round=P.name,config_sha256=canonical(cfg),round_sha256=sha("round.json"),source_sha256=sha(program),plan_sha256=plan["plan_sha256"],argv=argv,audit=audit,primary=quota,scope="bounded training and audit, no closure without controller")
 write(name+".auth",auth)
 env=dict(os.environ,OMP_NUM_THREADS="4",CUDA_VISIBLE_DEVICES="0",MUJOCO_GL="egl",PYTHONPATH=f"{P}/payload/source-v2:{S}/openvla-oft:{S}/LIBERO",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
 p=subprocess.Popen(["bash","-c",'timeout 1350 "${@:1:4}" && timeout 90 "${@:5}"; rc=$?; echo $rc > '+name+'.exit; exit $rc',"--"]+argv+audit,stdin=subprocess.DEVNULL,stdout=open(name+".log","x"),stderr=subprocess.STDOUT,env=env,start_new_session=True)
 print(p.pid,auth["config_sha256"]);write(name+'.pid.json',dict(pid=p.pid,time=time.time()))
