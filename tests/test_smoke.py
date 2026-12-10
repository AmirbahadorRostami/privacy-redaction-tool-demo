"""Fictional fixture and label-isolation boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from redact.contracts import ContractError
from redact.policy import load_policy
from redact.smoke import load_inputs,validate_labels,laya_payload,qwen_messages
ROOT=Path(__file__).resolve().parents[1]
INPUTS=ROOT/'data/smoke/inputs.json'
LABELS=ROOT/'data/smoke/proposed-labels.json'
POLICY=ROOT/'config/privacy-policy-v1.0.json'


def test_twenty_development_prompts_have_separate_unapproved_labels():
    prompts=load_inputs(INPUTS)
    assert len(prompts)==len({p['prompt_id'] for p in prompts})==20
    labels=validate_labels(LABELS,prompts)
    assert labels['status']=='DRAFT_REQUIRES_ROHAN_APPROVAL'
    assert {x['prompt_id'] for x in labels['examples']}=={p['prompt_id'] for p in prompts}
    cases={v for ex in labels['examples'] for v in ex['cases']}
    assert {'clean','same_date_different_roles','partial_address','embedded_instructions','emoji','combining_characters'}<=cases
    actions={f['action'] for ex in labels['examples'] for f in ex['findings']}
    assert actions=={'REDACT','KEEP','REVIEW'}
    assert {c['category'] for p in prompts for c in p['candidates']}=={'PERSON','EMAIL','PHONE','HOME_ADDRESS','DOB'}


@pytest.mark.parametrize('change', ['extra','duplicate','bool_offset','out_of_bounds','bad_category','empty_span','surrogate','expected_leak','wrong_split'])
def test_malformed_inputs_rejected(tmp_path,change):
    data=json.loads(INPUTS.read_text())
    p=data['prompts'][0]
    if change=='extra':p['annotation_reason']='secret hint'
    elif change=='duplicate':data['prompts'][1]['prompt_id']=p['prompt_id']
    elif change=='bool_offset':p['candidates'][0]['start']=True
    elif change=='out_of_bounds':p['candidates'][0]['end']=999
    elif change=='bad_category':p['candidates'][0]['category']='OTHER'
    elif change=='empty_span':p['candidates'][0]['end']=p['candidates'][0]['start']
    elif change=='surrogate':p['text']='bad\ud800'
    elif change=='expected_leak':p['candidates'][0]['expected']='REDACT'
    else:data['split']='test'
    path=tmp_path/'inputs.json';path.write_text(json.dumps(data))
    with pytest.raises(ContractError):load_inputs(path)


@pytest.mark.parametrize('change', ['missing','unknown_action','unknown_candidate','duplicate','extra'])
def test_bad_or_misaligned_labels_rejected(tmp_path,change):
    data=json.loads(LABELS.read_text())
    if change=='missing':data['examples'].pop()
    elif change=='unknown_action':data['examples'][0]['findings'][0]['action']='MASK'
    elif change=='unknown_candidate':data['examples'][0]['findings'][0]['candidate_id']='wrong'
    elif change=='duplicate':data['examples'][1]['prompt_id']=data['examples'][0]['prompt_id']
    else:data['examples'][0]['unexpected']=True
    path=tmp_path/'labels.json';path.write_text(json.dumps(data))
    with pytest.raises(ContractError):validate_labels(path,load_inputs(INPUTS))


def test_laya_marks_selected_repeated_occurrence_without_expected_label():
    p=load_inputs(INPUTS)[16];policy=load_policy(POLICY)
    payload=laya_payload(p,p['candidates'][1],policy)
    assert payload['state']['text']==p['text']
    assert payload['state']['candidate']=={'start':51,'end':57,'category':'DOB','text':'May 12'}
    assert payload['state']['marked_text']=='My birthday is May 12. The application deadline is <candidate>May 12</candidate>. Summarize the deadline.'
    assert list(payload['questions']['action']['criteria'])==['REDACT','KEEP','REVIEW']
    assert payload['questions']['action']['type']=='choice'
    assert set(payload['state'])=={'text','candidate','marked_text','policy'}
    assert set(payload)=={'state','questions'}


def test_qwen_receives_original_text_without_candidate_or_gold_hints():
    p=load_inputs(INPUTS)[18];msgs=qwen_messages(p,load_policy(POLICY))
    assert msgs[0]['role']=='system'
    assert 'input data' in msgs[0]['content']
    assert msgs[1]['content']==json.dumps({'text':p['text']},ensure_ascii=False)
    assert 'candidate_id' not in json.dumps(msgs)


def test_qwen_teaches_per_quote_occurrences_with_grounded_examples():
    from redact.smoke_probe import check_response

    prompt=load_inputs(INPUTS)[0]
    messages=qwen_messages(prompt,load_policy(POLICY))
    example_lines=[line for line in messages[0]['content'].splitlines()
                   if line.startswith('Occurrence examples: ')]
    assert example_lines, 'Qwen needs explicit examples separating quote occurrence from finding order'
    examples=json.loads(example_lines[0].removeprefix('Occurrence examples: '))
    assert len(examples)==2
    for example in examples:
        raw={'choices':[{'finish_reason':'stop','message':{'content':json.dumps(example['output'])}}]}
        parsed=check_response('qwen',raw,example['text'])
        assert {'findings':[{key:value for key,value in finding.items() if key!='context'}
                            for finding in parsed['findings']]}==example['output']

    distinct=examples[0]['output']['findings']
    assert len(distinct)==2 and distinct[0]['quote']!=distinct[1]['quote']
    assert [finding['occurrence'] for finding in distinct]==[1,1]
    repeated=examples[1]['output']['findings']
    assert len(repeated)==2 and repeated[0]['quote']==repeated[1]['quote']
    assert [finding['occurrence'] for finding in repeated]==[1,2]
    assert messages[1]['content']==json.dumps({'text':prompt['text']},ensure_ascii=False)


def test_emoji_and_combining_offsets_preserve_source_exactly():
    prompts=load_inputs(INPUTS)
    p=prompts[15];c=p['candidates'][0]
    assert (c['start'],c['end'],p['text'][c['start']:c['end']])==(12,21,'Maya Chen')
    p=prompts[19];c=p['candidates'][0]
    assert p['text'][c['start']:c['end']]=='Zoe\u0308 Vale'
