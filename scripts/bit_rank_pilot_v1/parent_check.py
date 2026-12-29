"""Verify selected archival data and upstream source in an isolated round."""
from pathlib import Path
import json,hashlib,sys,os,tarfile
P=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):h.update(b)
    return h.hexdigest()
def check():
    assert sha(P/'inputs.tar.gz')=='8a7bb4f61e11e7ca87da4ce7943d20bfd27cc2ad1aa8d4085ab15c41a0c21205'
    if not (P/'payload').exists():
        with tarfile.open(P/'inputs.tar.gz') as tar:
            for m in tar:
                assert m.isfile() and m.name.startswith('payload/') and '..' not in Path(m.name).parts
                assert not (P/m.name).exists()
                tar.extract(m,P)
    from qvla.extended_peft import student_contract
    from qvla.data_roles import check_disjoint,audit_training_inputs
    from scripts.audit_peft_calibration80 import audit
    from qvla.runtime_contract import assert_oft_runtime
    from qvla.official_quant_adapter import load_official_functions
    a=P/'payload/inputs'
    b=P/'payload/training/response-svd/steps-1000'
    cache=a/'inherited-pretraining-cache'
    art=json.load(open(b/'artifact.json'))
    assert art['gate']=='PASS_TRAIN_CONTRACT' and art['steps']==1000 and art['initialization']=='response-svd'
    assert art['checkpoint_identity']['sha256']=='b909ec7ebc9d41890a7b956118763af4a78e408ba7a39106d2be4b3109918340'
    assert art['training_manifest_sha256']==sha(a/'student80/manifest.json')
    assert art['adapter_sha256']==sha(b/'adapter.pt')
    assert art['teacher_cache_sha256']==sha(cache/'teacher-targets.pt')
    assert art['inherited_initial_factor_sha256']==sha(cache/'initial-adapter.pt')
    for row in json.load(open(a/'student80/manifest.json'))['samples']:
        assert sha(a/'student80'/row['file'])==row['sample_sha256']
    train,_=student_contract(a/'student80','B3')
    c=a/'calibration80'
    assert sha(c/'manifest.json')=='ae493d1fe3e32a5e64fb3658fee19b3528fb1c65ecd14c7f92f14ecb48d13742'
    cal=sorted(c.glob('sample-*.npz'))
    sa=audit(c,a/'trajectory-split.json')
    audit_training_inputs(cal,a/'trajectory-split.json')
    check_disjoint(train,cal)
    fork=assert_oft_runtime()
    load_official_functions(Path(os.environ['R'])/'sources/official-quantization-pinned-v2')
    return dict(gate="PASS_PARENT_INPUTS_ONLY",teacher=art['teacher_cache_sha256'],historical_adapter=art['adapter_sha256'],student80=len(train),calibration80=len(cal),disjoint=True,calibration_source=sa['gate'],llama=fork,checkpoint_required=art['checkpoint_identity']['sha256'],parent_tar="d0956ebefb3adb03d5b4b1cb057c5281e208b54a4b946b4cd109f1dd9121bf39")
if __name__=='__main__':
    info=check()
    with (P/'inputs-gate.json').open('x') as f:json.dump(info,f,indent=2)
    print(info)