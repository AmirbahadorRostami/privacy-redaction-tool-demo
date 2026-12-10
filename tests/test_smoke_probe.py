"""Real fixture/CLI boundaries with controlled fakes only at optional model loading."""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from redact.contracts import ContractError
from redact.policy import load_policy
from redact.smoke import load_inputs
from redact import smoke_probe as sp
ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'data/smoke/inputs.json';LABELS=ROOT/'data/smoke/proposed-labels.json'
POLICY=ROOT/'config/privacy-policy-v1.0.json'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def approval(tmp_path):
    doc={'schema_version':'1','reviewer':'Rohan','approved_at':'2026-11-12T15:00:00-05:00',
         'inputs_sha256':digest(INPUTS),'labels_sha256':digest(LABELS),'policy_sha256':digest(POLICY)}
    path=tmp_path/'fictional-test-approval.json';path.write_text(json.dumps(doc))
    return path


def test_approval_binds_exact_inputs_labels_and_policy(approval,tmp_path):
    sp.verify_approval(approval,INPUTS,LABELS,load_policy(POLICY))
    changed=tmp_path/'labels.json';changed.write_bytes(LABELS.read_bytes()+b'\n')
    with pytest.raises(ContractError):sp.verify_approval(approval,INPUTS,changed,load_policy(POLICY))


@pytest.mark.parametrize('field,value',[('reviewer','Agent'),('approved_at','2026-11-12'),
    ('inputs_sha256','f'*64),('policy_sha256','f'*64),('schema_version','2')])
def test_invalid_approval_rejected(approval,field,value):
    doc=json.loads(approval.read_text());doc[field]=value;approval.write_text(json.dumps(doc))
    with pytest.raises(ContractError):sp.verify_approval(approval,INPUTS,LABELS,load_policy(POLICY))


def assets(tmp_path,kind='qwen'):
    model=tmp_path/'fictional.gguf';model.write_bytes(b'fictional model bytes')
    manifest=tmp_path/'assets.json'
    manifest.write_text(json.dumps({'schema_version':'1','assets':[{'asset_id':'fictional','kind':'model',
        'source':'https://example.org/model','revision':'1'*40,'license':'LicenseRef-Fictional',
        'filename':model.name,'sha256':digest(model)}]}))
    return manifest,model


def test_assets_verified_by_hash_and_local_path(tmp_path):
    manifest,model=assets(tmp_path)
    assert sp.verify_assets(manifest,model,'qwen')[0]['sha256']==digest(model)
    model.write_bytes(b'changed')
    with pytest.raises(ContractError):sp.verify_assets(manifest,model,'qwen')


@pytest.mark.parametrize('field,value',[('filename','../escape.gguf'),('revision','main'),('license',''),('sha256','A'*64)])
def test_bad_asset_metadata_rejected(tmp_path,field,value):
    manifest,model=assets(tmp_path);doc=json.loads(manifest.read_text());doc['assets'][0][field]=value;manifest.write_text(json.dumps(doc))
    with pytest.raises(ContractError):sp.verify_assets(manifest,model,'qwen')


def test_laya_rejects_uninventoried_local_files(tmp_path):
    manifest,model=assets(tmp_path)
    directory=tmp_path/'checkpoint';directory.mkdir();(directory/model.name).write_bytes(model.read_bytes())
    (directory/'extra.json').write_text('{}')
    with pytest.raises(ContractError):sp.verify_assets(manifest,directory,'laya')


def laya_raw():return {'answers':{'action':{'type':'choice','choice':'KEEP'}},
                       'usage':{'truncated':False,'state_tokens_dropped':0,'input_tokens':123,'output_tokens':0}}


def qwen_raw(content='{"findings":[]}',reason='stop'):
    return {'choices':[{'finish_reason':reason,'message':{'content':content}}],
            'usage':{'prompt_tokens':123,'completion_tokens':7,'total_tokens':130}}


@pytest.mark.parametrize('raw',[{'answers':{'action':{'type':'choice','choice':'MASK'}},'usage':{}},
    {'answers':{},'usage':{}},dict(laya_raw(),usage={'truncated':True}),
    dict(laya_raw(),usage={'truncated':False,'state_tokens_dropped':1}),
    dict(laya_raw(),usage={'options':{'action':{'collapsed':True}}})])
def test_bad_or_truncated_laya_response_is_error(raw):
    with pytest.raises(ContractError):sp.check_response('laya',raw,'fictional')


@pytest.mark.parametrize('content,reason', [('not-json','stop'),('{"findings":[]}','length'),
    ('{"findings":[],"extra":1}','stop'),
    ('{"findings":[{"quote":"May","occurrence":true,"category":"DOB","action":"REDACT"}]}','stop'),
    ('{"findings":[{"quote":"May","occurrence":3,"category":"DOB","action":"REDACT"}]}','stop')])
def test_invalid_or_truncated_qwen_output_is_error(content,reason):
    with pytest.raises(ContractError):sp.check_response('qwen',qwen_raw(content,reason),'May May')


def test_valid_empty_and_repeated_quote_responses():
    assert sp.check_response('qwen',qwen_raw(),'May May')=={'findings':[]}
    raw=qwen_raw('{"findings":[{"quote":"May","occurrence":2,"category":"DOB","action":"REVIEW"}]}')
    assert sp.check_response('qwen',raw,'May May')['findings'][0]['occurrence']==2
    assert sp.check_response('laya',laya_raw(),'fictional')=={'action':'KEEP'}


def test_finding_position_cannot_replace_a_quotes_literal_occurrence():
    text='Email river@example.org or call +1 202-555-0106.'
    findings=[{'quote':'river@example.org','occurrence':1,'category':'EMAIL','action':'REDACT'},
              {'quote':'+1 202-555-0106','occurrence':2,'category':'PHONE','action':'REDACT'}]
    raw=qwen_raw(json.dumps({'findings':findings}))
    original=deepcopy(raw)
    with pytest.raises(ContractError,match='quotation occurrence'):
        sp.check_response('qwen',raw,text)
    assert raw==original
    findings[1]['occurrence']=1
    assert sp.check_response('qwen',qwen_raw(json.dumps({'findings':findings})),text)=={
        'findings':[dict(finding,context=[text]) for finding in findings]}


def test_qwen_adds_context_for_each_exact_occurrence_without_changing_raw():
    text='My birthday is May 12. The deadline is May 12.'
    findings=[{'quote':'May 12','occurrence':1,'category':'DOB','action':'REDACT'},
              {'quote':'May 12','occurrence':2,'category':'DOB','action':'REVIEW'}]
    raw=qwen_raw(json.dumps({'findings':findings}));original=deepcopy(raw)
    assert sp.check_response('qwen',raw,text)=={'findings':[
        dict(findings[0],context=['My birthday is May 12.']),
        dict(findings[1],context=['The deadline is May 12.'])]}
    assert raw==original


@pytest.mark.parametrize('text,quote,occurrence,context',[
    ('First part. Second part? Third.', 'part. Second part',1,['First part.','Second part?']),
    ('🙂 Zoe\u0308 Vale called. Then left.', 'Zoe\u0308 Vale',1,['🙂 Zoe\u0308 Vale called.']),
    ('aaaa. Then left.', 'aa',2,['aaaa.']),
])
def test_qwen_context_keeps_source_unicode_and_overlapping_quote_semantics(text,quote,occurrence,context):
    finding={'quote':quote,'occurrence':occurrence,'category':'PERSON','action':'REVIEW'}
    raw=qwen_raw(json.dumps({'findings':[finding]}))
    assert sp.check_response('qwen',raw,text)=={'findings':[dict(finding,context=context)]}


def test_qwen_rejects_model_supplied_context_and_invalid_later_findings():
    finding={'quote':'Mira','occurrence':1,'category':'PERSON','action':'REVIEW'}
    forged=dict(finding,context=['A fabricated sentence.'])
    for findings in [[forged],[finding,dict(finding,occurrence=2)]]:
        raw=qwen_raw(json.dumps({'findings':findings}));original=deepcopy(raw)
        with pytest.raises(ContractError):sp.check_response('qwen',raw,'Mira called.')
        assert raw==original


def test_runtime_loader_sets_offline_before_import_and_uses_local_api(monkeypatch,tmp_path):
    calls=[]
    def imported(name):
        assert sp.os.environ['HF_HUB_OFFLINE']=='1'
        if name=='laya':
            return SimpleNamespace(load=lambda path,**kw:calls.append((path,kw)) or SimpleNamespace(device='cpu'))
        return SimpleNamespace(Llama=lambda **kw:calls.append(kw) or SimpleNamespace())
    monkeypatch.setattr(sp.importlib,'import_module',imported)
    sp.load_runtime('laya',tmp_path,device='cpu')
    assert calls[0]==(str(tmp_path.resolve()),{'device':'cpu','backend':'eager'})
    sp.load_runtime('qwen',tmp_path/'fictional.gguf',n_gpu_layers=0)
    assert calls[1]['model_path']==str((tmp_path/'fictional.gguf').resolve())
    assert calls[1]['verbose'] is False


def test_model_free_validate_cli_exits_without_model_packages():
    result=subprocess.run([sys.executable,'-m','redact.smoke_probe','validate'],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert '20' in result.stdout and 'DRAFT' in result.stdout


def test_probe_cannot_run_without_approval_and_assets(tmp_path):
    result=subprocess.run([sys.executable,'-m','redact.smoke_probe','run','--detector','qwen',
        '--model',str(tmp_path/'missing.gguf'),'--assets',str(tmp_path/'assets.json'),
        '--approval',str(tmp_path/'approval.json'),'--output',str(tmp_path/'out.jsonl')],
        cwd=ROOT,capture_output=True,text=True)
    assert result.returncode!=0
    assert not (tmp_path/'out.jsonl').exists()


def test_probe_records_all_twenty_qwen_attempts_and_never_overwrites(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path);calls=[]
    class Fake:
        def create_chat_completion(self,**kw):
            calls.append(kw);return qwen_raw()
        def close(self):pass
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:Fake())
    out=tmp_path/'probe.jsonl'
    args=['run','--detector','qwen','--model',str(model),'--assets',str(manifest),
          '--approval',str(approval),'--output',str(out)]
    assert sp.main(args)==0
    records=[json.loads(x) for x in out.read_text().splitlines()]
    assert len(calls)==20
    assert calls[0]['temperature']==0 and calls[0]['response_format']['type']=='json_object'
    assert all('candidate_id' not in json.dumps(x['messages']) for x in calls)
    assert len([r for r in records if r['record_type']=='attempt'])==20
    assert records[-1]['status']=='COMPLETE'
    assert all('findings' not in r for r in records if r['record_type']=='run')
    expected_hash=hashlib.sha256(b''.join((ROOT/'src/redact'/name).read_bytes()
        for name in ('smoke_probe.py','smoke.py','context.py'))).hexdigest()
    assert records[0]['code_sha256']==expected_hash
    original=out.read_bytes();assert sp.main(args)!=0;assert out.read_bytes()==original


def test_laya_calls_candidates_only_and_records_clean_skip(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path)
    directory=tmp_path/'checkpoint';directory.mkdir();(directory/model.name).write_bytes(model.read_bytes())
    calls=[]
    class Fake:
        device='cpu'
        def predict(self,state,questions,**kw):
            calls.append((state,questions,kw));return laya_raw()
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:Fake())
    out=tmp_path/'probe.jsonl'
    assert sp.main(['run','--detector','laya','--model',str(directory),'--assets',str(manifest),
                    '--approval',str(approval),'--output',str(out)])==0
    expected=sum(len(p['candidates']) for p in load_inputs(INPUTS))
    assert len(calls)==expected
    assert calls[0][2]=={'max_len':4096,'head_max_len':192}
    records=[json.loads(x) for x in out.read_text().splitlines()]
    assert any(r.get('status')=='SKIPPED_NO_CANDIDATES' and r['prompt_id']=='smoke-10' for r in records)


def test_runtime_failures_retained_and_exit_nonzero(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path)
    class Broken:
        def create_chat_completion(self,**kw):raise RuntimeError('fictional sentinel error')
        def close(self):pass
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:Broken())
    out=tmp_path/'probe.jsonl'
    assert sp.main(['run','--detector','qwen','--model',str(model),'--assets',str(manifest),
                    '--approval',str(approval),'--output',str(out)])!=0
    text=out.read_text();records=[json.loads(x) for x in text.splitlines()]
    assert records[-1]['status']=='COMPLETE_WITH_ERRORS'
    assert sum(r.get('error_code')=='INFERENCE_ERROR' for r in records)==20
    assert 'fictional sentinel error' not in text


def test_unserializable_sdk_result_still_records_failed_attempts(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path)
    class Invalid:
        def create_chat_completion(self,**kw):return {'bad':object()}
        def close(self):pass
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:Invalid())
    out=tmp_path/'probe.jsonl'
    assert sp.main(['run','--detector','qwen','--model',str(model),'--assets',str(manifest),
                    '--approval',str(approval),'--output',str(out)])!=0
    records=[json.loads(x) for x in out.read_text().splitlines()]
    attempts=[r for r in records if r['record_type']=='attempt']
    assert len(attempts)==20
    assert all(r['error_code']=='INVALID_RESPONSE' and r['raw_response'] is None for r in attempts)


def test_interrupt_records_incomplete_end_and_exit130(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path)
    class Interrupted:
        def create_chat_completion(self,**kw):raise KeyboardInterrupt()
        def close(self):pass
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:Interrupted())
    out=tmp_path/'probe.jsonl'
    assert sp.main(['run','--detector','qwen','--model',str(model),'--assets',str(manifest),
                    '--approval',str(approval),'--output',str(out)])==130
    records=[json.loads(x) for x in out.read_text().splitlines()]
    assert records[-1]['status']=='INCOMPLETE'


def test_close_failure_cannot_leave_a_complete_footer(tmp_path,approval,monkeypatch):
    manifest,model=assets(tmp_path)
    class CloseFailure:
        def create_chat_completion(self,**kw):return qwen_raw()
        def close(self):raise RuntimeError('fictional close sentinel')
    monkeypatch.setattr(sp,'load_runtime',lambda *a,**kw:CloseFailure())
    out=tmp_path/'probe.jsonl'
    assert sp.main(['run','--detector','qwen','--model',str(model),'--assets',str(manifest),
                    '--approval',str(approval),'--output',str(out)])!=0
    text=out.read_text();records=[json.loads(x) for x in text.splitlines()]
    assert records[-1]['status']=='INCOMPLETE'
    assert any(r.get('error_code')=='CLOSE_ERROR' for r in records)
    assert 'fictional close sentinel' not in text
