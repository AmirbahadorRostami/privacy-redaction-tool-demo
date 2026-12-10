"""Standalone fictional-input runtime probes; actual compatibility is accepted in H04."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

from .contracts import ACTIONS, CATEGORIES, ContractError, _require, _utf8
from .context import sentence_context
from .policy import load_policy
from .smoke import (QWEN_SCHEMA, _unique, fields, label, load_inputs, laya_payload,
                    qwen_messages, read_json, validate_labels)


def file_hash(path):
    try:
        with Path(path).open('rb') as f:
            digest=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        return digest.hexdigest()
    except OSError:
        raise ContractError('Invalid local evidence file') from None


def verify_approval(path,inputs,labels,policy):
    doc=read_json(path)
    fields(doc,('schema_version','reviewer','approved_at','inputs_sha256','labels_sha256','policy_sha256'))
    _require(doc['schema_version']=='1' and doc['reviewer']=='Rohan','human smoke approval')
    try:stamp=datetime.fromisoformat(doc['approved_at'])
    except (TypeError,ValueError):raise ContractError('Invalid approval timestamp') from None
    _require(stamp.tzinfo is not None and stamp.utcoffset() is not None,'approval timezone')
    _require(doc['inputs_sha256']==file_hash(inputs) and doc['labels_sha256']==file_hash(labels)
             and doc['policy_sha256']==policy.revision,'stale smoke approval')
    return doc


def verify_assets(path,model,kind):
    doc=read_json(path);fields(doc,('schema_version','assets'))
    _require(doc['schema_version']=='1' and type(doc['assets']) is list and bool(doc['assets']),'asset inventory')
    model=Path(model)
    _require(not model.is_symlink(),'model symlink')
    model=model.resolve();root=model if kind=='laya' else model.parent
    _require(model.is_dir() if kind=='laya' else model.is_file() and model.suffix.lower()=='.gguf','local model path')
    expected=set();ids=set()
    for asset in doc['assets']:
        fields(asset,('asset_id','kind','source','revision','filename','license','sha256'))
        for key in ('asset_id','source','license','filename'):label(asset[key])
        _require(asset['kind']=='model' and asset['asset_id'] not in ids,'model asset ID');ids.add(asset['asset_id'])
        _require(type(asset['revision']) is str and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}',asset['revision']) is not None,'immutable model revision')
        _require(asset['source'].startswith('https://'),'asset source')
        _require(type(asset['sha256']) is str and re.fullmatch(r'[0-9a-f]{64}',asset['sha256']) is not None,'asset hash')
        relative=Path(asset['filename'])
        _require(not relative.is_absolute() and '..' not in relative.parts,'asset relative path')
        local=root/relative
        _require(local.is_file() and not local.is_symlink() and local.resolve().is_relative_to(root),'local asset file')
        _require(asset['filename'] not in expected,'duplicate asset path');expected.add(asset['filename'])
        _require(file_hash(local)==asset['sha256'],'changed model asset')
    if kind=='laya':
        actual=set()
        for p in root.rglob('*'):
            _require(not p.is_symlink(),'model tree symlink')
            if p.is_file():actual.add(p.relative_to(root).as_posix())
        _require(actual==expected,'uninventoried model files')
    else:_require(expected=={model.name},'GGUF inventory')
    return doc['assets']


def check_response(kind,raw,text):
    _require(type(raw) is dict,'runtime response')
    if kind=='laya':
        usage=raw.get('usage');answers=raw.get('answers')
        _require(type(usage) is dict and type(answers) is dict and set(answers)=={'action'},'typed response')
        _require(usage.get('truncated') is False and usage.get('state_tokens_dropped')==0
                 and type(usage.get('state_tokens_dropped')) is int and not usage.get('options'),'Laya truncation/options')
        answer=answers['action']
        _require(type(answer) is dict and answer.get('type')=='choice'
                 and type(answer.get('choice')) is str and answer['choice'] in ACTIONS,'typed action')
        return {'action':answer['choice']}
    return {'findings':[dict(f,context=sentence_context(text,start,end))
                        for f,start,end in ground_qwen_response(raw, text)]}


class QwenOutputLimit(ContractError):
    """Qwen stopped at the output cap before returning a complete response."""


def ground_qwen_response(raw, text):
    """Validate the whole response and return exact original-coordinate spans."""
    _require(type(raw) is dict and 'error' not in raw, 'runtime response')
    choices = raw.get('choices')
    _require(type(choices) is list and len(choices) == 1 and type(choices[0]) is dict,
             'chat choices')
    choice = choices[0]
    if choice.get('finish_reason') == 'length':
        raise QwenOutputLimit('Invalid generation completion')
    _require(choice.get('finish_reason') == 'stop', 'generation completion')
    message = choice.get('message')
    _require(type(message) is dict, 'chat message')
    content = message.get('content')
    _require(type(content) is str, 'chat content')
    try:
        doc = json.loads(content, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ContractError('Invalid findings JSON') from None
    fields(doc, ('findings',))
    _require(type(doc['findings']) is list, 'findings list')
    grounded = []
    for finding in doc['findings']:
        fields(finding, ('quote', 'occurrence', 'category', 'action'))
        quote = finding['quote']
        _require(bool(_utf8(quote, 'quotation')), 'nonempty quotation')
        matches = [start for start in range(len(text)) if text.startswith(quote, start)]
        occurrence = finding['occurrence']
        _require(type(occurrence) is int and 1 <= occurrence <= len(matches),
                 'quotation occurrence')
        category, action = finding['category'], finding['action']
        _require(type(category) is str and category in CATEGORIES, 'category')
        _require(type(action) is str and action in ('REDACT', 'REVIEW'), 'action')
        start = matches[occurrence - 1]
        grounded.append((finding, start, start + len(quote)))
    return grounded


def load_runtime(kind,model,*,device='cpu',n_ctx=4096,n_gpu_layers=0):
    # Force offline even if a parent shell set these to zero. No hub ID reaches load().
    for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'):os.environ[key]='1'
    if kind=='laya':
        return importlib.import_module('laya').load(str(Path(model).resolve()),device=device,backend='eager')
    return importlib.import_module('llama_cpp').Llama(model_path=str(Path(model).resolve()),n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,seed=0,verbose=False)


def package_version(name):
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:return 'not-installed'


def run_probe(args,prompts,policy,approval,assets):
    # x prevents overwriting even after a concurrent process passed preflight.
    with Path(args.output).open('x',encoding='utf-8') as out:
        def emit(record):
            out.write(json.dumps(record,ensure_ascii=True,allow_nan=False)+'\n');out.flush()
        header={'record_type':'run','schema_version':'1','status':'RUNNING','detector':args.detector,
            'started_at':datetime.now(timezone.utc).isoformat(),'inputs_sha256':file_hash(args.inputs),
            'labels_sha256':file_hash(args.labels),'policy_id':policy.policy_id,'policy_revision':policy.revision,
            'approval':approval,'assets':assets,'python':sys.version.split()[0],'platform':sys.platform,
            'packages':{'laya':package_version('laya'),'llama-cpp-python':package_version('llama-cpp-python')},
            'settings':{'device':args.device if args.detector=='laya' else None,'n_ctx':args.n_ctx,
                        'max_len':args.max_len,'head_max_len':args.head_max_len,'max_tokens':args.max_tokens,
                        'n_gpu_layers':args.n_gpu_layers,'temperature':0,'seed':0},
            'code_sha256':hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes()
                for name in ('smoke_probe.py','smoke.py','context.py'))).hexdigest(),
            'purpose':'fictional-development-runtime-probe; not detector performance or H04 acceptance'}
        emit(header);errors=0;attempts=0;runtime=None;start=time.perf_counter();load_seconds=None;status='INCOMPLETE';exit_code=0
        try:
            runtime=load_runtime(args.detector,args.model,device=args.device,n_ctx=args.n_ctx,n_gpu_layers=args.n_gpu_layers)
            load_seconds=time.perf_counter()-start
            for prompt in prompts:
                candidates=prompt['candidates'] if args.detector=='laya' else [None]
                if not candidates:
                    emit({'record_type':'attempt','prompt_id':prompt['prompt_id'],'status':'SKIPPED_NO_CANDIDATES',
                          'reason':'Typed-choice probe has no scanner; clean input is not tested end to end.'})
                for candidate in candidates:
                    attempts+=1;raw=None;error=None;parsed=None;started=time.perf_counter()
                    try:
                        if args.detector=='laya':
                            payload=laya_payload(prompt,candidate,policy)
                            raw=runtime.predict(payload['state'],payload['questions'],max_len=args.max_len,head_max_len=args.head_max_len)
                        else:
                            raw=runtime.create_chat_completion(messages=qwen_messages(prompt,policy),temperature=0,
                                max_tokens=args.max_tokens,response_format={'type':'json_object','schema':QWEN_SCHEMA})
                        # Check serializability before persisting SDK objects; do not stringify unknown objects.
                        try:
                            json.dumps(raw,allow_nan=False)
                        except (TypeError,ValueError):
                            raw=None
                            raise ContractError('Unserializable runtime response') from None
                        parsed=check_response(args.detector,raw,prompt['text'])
                    except ContractError:error='INVALID_RESPONSE';errors+=1
                    except Exception:error='INFERENCE_ERROR';errors+=1
                    emit({'record_type':'attempt','prompt_id':prompt['prompt_id'],
                        'candidate_id':candidate['candidate_id'] if candidate else None,
                        'status':'ERROR' if error else 'COMPLETE','error_code':error,'raw_response':raw,
                        'parsed':parsed,'elapsed_seconds':time.perf_counter()-started,
                        'actual_device':str(getattr(runtime,'device','llama-cpp; inspect backend separately'))})
            verify_assets(args.assets,Path(args.model),args.detector)
            status='COMPLETE_WITH_ERRORS' if errors else 'COMPLETE'
        except KeyboardInterrupt:
            emit({'record_type':'error','error_code':'INTERRUPTED'});exit_code=130
        except Exception:
            emit({'record_type':'error','error_code':'LOAD_OR_RUN_ERROR'});exit_code=1
        finally:
            if args.detector=='qwen' and runtime is not None:
                try:runtime.close()
                except Exception:
                    emit({'record_type':'error','error_code':'CLOSE_ERROR'})
                    status='INCOMPLETE';errors+=1
                    if not exit_code:exit_code=1
            emit({'record_type':'end','status':status,'attempts':attempts,'errors':errors,
                  'load_seconds':load_seconds,'elapsed_seconds':time.perf_counter()-start,
                  'process_peak_rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  'process_peak_rss_unit':'bytes' if sys.platform=='darwin' else 'KiB'})
        return exit_code or int(errors>0)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('validate','run'):
        p=sub.add_parser(name)
        p.add_argument('--inputs',default='data/smoke/inputs.json');p.add_argument('--labels',default='data/smoke/proposed-labels.json')
        p.add_argument('--policy',default='config/privacy-policy-v1.0.json')
        if name=='run':
            p.add_argument('--detector',choices=('laya','qwen'),required=True)
            for flag in ('model','assets','approval','output'):p.add_argument('--'+flag,required=True)
            p.add_argument('--device',choices=('cpu','mps'),default='cpu')
            p.add_argument('--n-ctx',type=int,default=4096);p.add_argument('--max-len',type=int,default=4096)
            p.add_argument('--head-max-len',type=int,default=192);p.add_argument('--max-tokens',type=int,default=512)
            p.add_argument('--n-gpu-layers',type=int,default=0)
    args=parser.parse_args(argv)
    try:
        prompts=load_inputs(args.inputs);labels=validate_labels(args.labels,prompts);policy=load_policy(args.policy)
        _require(labels['policy_id']==policy.policy_id,'fixture policy identity')
        if args.command=='validate':
            print('20 development prompts validated; labels DRAFT_REQUIRES_ROHAN_APPROVAL; no model loaded.');return 0
        _require(all(getattr(args,key)>0 for key in ('n_ctx','max_len','head_max_len','max_tokens')),'positive runtime limits')
        _require(args.n_gpu_layers>=-1,'GPU layers')
        approval=verify_approval(args.approval,args.inputs,args.labels,policy)
        assets=verify_assets(args.assets,Path(args.model),args.detector)
        result=run_probe(args,prompts,policy,approval,assets)
        print('Synthetic probe finished; inspect the output status and errors.');return result
    except (ContractError,OSError):
        print('Probe preflight/output failed; check local fixtures, approval, inventory and output path.',file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
