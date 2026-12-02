"""Dual blind transcription, deterministic matching and conditional arbitration."""
import subprocess
from collections import Counter
from pathlib import Path
from paraling_bench.cli import call
from .data import digest,file_hash,load,read_bank,save,targets
from .runner import read_predictions,score_run,source_version
from .scoring import review_key
from .transcription import PROTOCOL,mode_for,compare,resolve


def validate_config(config: dict) -> None:
    roles={primary_role(config),'gpt','para',arbitrator_role(config)}
    if config.get('spoken_primary'):roles.add(config['spoken_primary'])
    modes=config.get('enabled_reading_modes',['pinyin','spoken'])
    if not isinstance(modes,list) or not modes or set(modes)-{'pinyin','spoken'}:
        raise ValueError('enabled_reading_modes must select pinyin/spoken')
    if 'spoken_arbitration' in config and type(config['spoken_arbitration']) is not bool:
        raise ValueError('spoken_arbitration must be boolean')
    for role in roles:
        spec=config.get('transcribers',{}).get(role,{})
        command=spec.get('command')
        if not isinstance(command,list) or not command or any(not isinstance(v,str) for v in command) or not spec.get('model'):
            raise ValueError(f'transcribers.{role}: command array and model required')
        if 'speech_bench.transcription_adapters' in command:
            for path in command:
                if path.endswith('.json'):
                    settings=load(Path(path))
                    if settings.get(role,{}).get('model')!=spec['model']:
                        raise ValueError(f'transcribers.{role}: declared model does not match adapter settings')


def arbitrator_role(config: dict) -> str:
    """Keep older explicitly configured Gemini runs readable."""
    return 'arbitrator' if 'arbitrator' in config.get('transcribers',{}) else 'gemini'


def primary_role(config: dict) -> str:
    """The common transcription route; legacy Qwen profiles remain supported."""
    return 'primary' if 'primary' in config.get('transcribers',{}) else 'qwen'


def route_description(config: dict) -> dict:
    primary=primary_role(config)
    result={}
    for mode,roles in [('pinyin',(primary,'gpt')),('spoken',('para',config.get('spoken_primary',primary)))]:
        routes=[{'role':r,'model':config['transcribers'][r]['model']} for r in roles]
        distinct=len({r['model'] for r in routes})
        result[mode]={'routes':routes,'enabled':mode in config.get('enabled_reading_modes',['pinyin','spoken']),'configured_distinct_model_ids':distinct,
                      'same_model_repeated':distinct<len(routes)}
    return result


def collect(role: str,requests: list[dict],config: dict,output: Path) -> dict:
    """Cache each audio/mode/model/command setting; only call uncached items."""
    spec=config['transcribers'][role]
    settings={p:file_hash(Path(p)) for p in spec['command'] if p.endswith('.json') and Path(p).is_file()}
    cache=Path(config.get('transcription_cache',str(output/'cache')));cache.mkdir(parents=True,exist_ok=True)
    results={};pending=[];keys={}
    for req in requests:
        key=digest({'audio':file_hash(Path(req['audio_path'])),'mode':req['mode'],'role':role,'spec':spec,'settings':settings,'protocol':PROTOCOL,
                    'adapter_source':file_hash(Path(__file__).with_name('transcription_adapters.py'))})
        keys[req['id']]=key;p=cache/(key+'.json')
        cached=load(p) if p.exists() else {}
        if cached.get('status')=='ok' and isinstance(cached.get('transcript'),str) and cached['transcript'].strip():
            results[req['id']]={**cached,'id':req['id']}
        else:pending.append(req)
    if pending:
        folder=output/role;folder.mkdir(exist_ok=True);save(folder/'requests.json',{'items':pending})
        try:
            raw=call(spec['command'],{'items':pending},config.get('batch_timeout_s',360*len(pending)+120))
            save(folder/'responses.json',raw)
            rows=raw.get('results');expected={r['id'] for r in pending}
            if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('wrong batch count')
            returned={r['id']:r for r in rows}
            if set(returned)!=expected:raise ValueError('unknown/duplicate/missing transcript IDs')
            for sid,row in returned.items():
                if row.get('status')=='ok' and (not isinstance(row.get('transcript'),str) or not row['transcript'].strip()):
                    returned[sid]={'status':'failed','reason':'invalid_transcript'}
            results.update(returned)
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,subprocess.TimeoutExpired) as exc:
            save(folder/'error.json',{'role':role,'stage':'transcription','error_type':type(exc).__name__})
            results.update({r['id']:{'status':'failed','reason':type(exc).__name__} for r in pending})
        for req in pending:
            row=results[req['id']]
            if row.get('status')=='ok':save(cache/(keys[req['id']]+'.json'),row)
    save(output/(role+'_transcripts.json'),results)
    return results


def judge_run(dataset: Path,run_dir: Path,config_path: Path,output: Path,resume: bool=False) -> dict:
    items=read_bank(dataset);config=load(config_path);validate_config(config)
    manifest=load(run_dir/'manifest.json')
    if digest(items)!=manifest['dataset_hash']:raise ValueError('judge: dataset mismatch')
    selected=[i for i in items if i['id'] in manifest['ids']]
    if len(selected)!=len(manifest['ids']):raise ValueError('judge: invalid selected IDs')
    predictions=read_predictions(run_dir/'predictions.jsonl',{i['id'] for i in selected});requests=[];unready={}
    for item in selected:
        p=predictions.get(item['id'])
        if item['module']!='读法' or not p or p.get('status')!='ok':continue
        audio=(run_dir/p['audio_path']).resolve()
        if not audio.is_file() or file_hash(audio)!=p['audio_sha256']:raise ValueError(f"{item['id']}: audio missing or changed")
        if mode_for(item) not in config.get('enabled_reading_modes',['pinyin','spoken']):
            unready[item['id']]={s:{'verdict':'unknown','reason':'mode_disabled'} for s in targets(item)}
            continue
        checks={span:compare(item,span,{'status':'failed'}) for span in targets(item)}
        if all(c.get('reason') in ('pronunciation_gold_not_ready','pinyin_gold_not_ready') for c in checks.values()):
            unready[item['id']]=checks
        else:requests.append({'id':item['id'],'audio_path':str(audio),'mode':mode_for(item)})
    files={p:file_hash(Path(p)) for spec in config['transcribers'].values() for p in spec['command'] if p.endswith('.json') and Path(p).is_file()}
    metadata={'dataset_hash':digest(items),'config_hash':digest(config),'settings_hashes':files,
              'predictions_hash':file_hash(run_dir/'predictions.jsonl'),'selected_ids':manifest['ids'],'protocol':PROTOCOL,**source_version()}
    if output.exists():
        if not resume or not (output/'manifest.json').exists() or load(output/'manifest.json')!=metadata:
            raise ValueError('judge: existing directory or resume mismatch')
    else:output.mkdir(parents=True);save(output/'manifest.json',metadata)
    if (output/'scores').exists():raise ValueError('judge: scores already exist; use score for offline replay')
    save(output/'dataset.json',items);save(output/'predictions.json',predictions)
    primary=primary_role(config)
    spoken_primary=config.get('spoken_primary',primary)
    first=collect(primary,[r for r in requests if r['mode']=='pinyin' or spoken_primary==primary],config,output)
    if spoken_primary!=primary:
        first.update(collect(spoken_primary,[r for r in requests if r['mode']=='spoken'],config,output))
    gpt=collect('gpt',[r for r in requests if r['mode']=='pinyin'],config,output)
    para=collect('para',[r for r in requests if r['mode']=='spoken'],config,output)
    lookup={i['id']:i for i in selected};evidence={};arbitrate=[]
    for req in requests:
        sid=req['id'];item=lookup[sid];other=gpt if req['mode']=='pinyin' else para
        entry={};needs=False
        for span in targets(item):
            other_role='gpt' if req['mode']=='pinyin' else 'para'
            a=compare(item,span,first[sid]);b=compare(item,span,other[sid]);_,conflict=resolve(a,b)
            first_role=primary if req['mode']=='pinyin' else spoken_primary
            entry[span]={'a':a,'b':b,'a_role':first_role,'a_model':config['transcribers'][first_role]['model'],
                         'b_role':other_role,'b_model':config['transcribers'][other_role]['model'],
                         'arbitration_triggered':conflict};needs|=conflict
        evidence[sid]=entry
        if needs and (req['mode']=='pinyin' or config.get('spoken_arbitration',True)):arbitrate.append(req)
    arbitration_role=arbitrator_role(config)
    arbitration=collect(arbitration_role,arbitrate,config,output)
    reviews={};counts=Counter()
    for req in requests:
        sid=req['id'];item=lookup[sid];decisions={}
        for span,entry in evidence[sid].items():
            called=entry['arbitration_triggered'] and sid in arbitration
            c=compare(item,span,arbitration[sid]) if called else None
            verdict,_=resolve(entry['a'],entry['b'],c)
            entry.update(c=c,verdict=verdict,arbitration_called=called);decisions[span]=verdict;counts[verdict]+=1
            if entry['arbitration_triggered']:counts['conflict_targets']+=1
            if called:
                counts['arbitration_targets']+=1;counts['arbitration_resolved']+=int(verdict!='unknown')
            for role in ('a','b'):
                if entry[role]['verdict']=='unknown':counts[role+':'+entry[role]['reason']]+=1
        reviews[sid]={'binding':review_key(item,predictions[sid]),'targets':decisions,'source':PROTOCOL}
    for sid,checks in unready.items():
        item=lookup[sid]
        reviews[sid]={'binding':review_key(item,predictions[sid]),'targets':{s:'unknown' for s in checks},'source':PROTOCOL}
        evidence[sid]={s:{'verdict':'unknown','reason':c['reason'],'arbitration_triggered':False} for s,c in checks.items()}
        for check in checks.values():counts['unknown']+=1;counts[check['reason']]+=1
    save(output/'target_evidence.json',evidence);save(output/'judgments.json',reviews)
    requested={r['id'] for r in requests}
    for item in selected:
        if item['module']=='读法' and item['id'] not in requested and item['id'] not in unready:
            n=len(targets(item));counts['unknown']+=n
            counts['prediction:'+predictions.get(item['id'],{}).get('status','missing')]+=n
    total=sum(counts[k] for k in ('pass','fail','unknown'));resolved=counts['pass']+counts['fail']
    save(output/'transcription_summary.json',{'protocol':PROTOCOL,'counts':dict(counts),'targets':total,
         'accuracy':counts['pass']/resolved if resolved else None,'coverage':resolved/total if total else None,
         'arbitration_calls':len(arbitrate),'arbitration_rate':counts['arbitration_targets']/total if total else None,
         'arbitrator_model':config['transcribers'][arbitration_role]['model'],
         'arbitrator_matches_primary_model':any(config['transcribers'][arbitration_role]['model']==config['transcribers'][r]['model'] for r in (primary,'gpt','para')),
         'transcription_routes':route_description(config),
         'spoken_arbitration_enabled':config.get('spoken_arbitration',True)})
    return score_run(dataset,run_dir,output/'scores',output/'judgments.json')
