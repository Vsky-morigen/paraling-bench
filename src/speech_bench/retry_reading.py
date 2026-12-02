"""Retry failed reading generations and retain per-attempt provenance in place."""
import argparse
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from paraling_bench.audio import validate_audio
from .data import digest, file_hash, load, read_bank, save, targets, model_input
from .runner import read_predictions, run
from .scoring import SCORING_VERSION, review_key, score_one, summarize


def atomic_json(path: Path, value) -> None:
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    save(temporary,value)
    temporary.replace(path)


def retry_reading(dataset: Path, config_path: Path, run_dir: Path, ids: str,
                  previous_dataset: Path | None = None) -> dict:
    items=read_bank(dataset);config=load(config_path);manifest=load(run_dir/'manifest.json')
    if digest(config)!=manifest['config_hash']:
        raise ValueError('retry: model configuration does not match original run')
    old_items=read_bank(previous_dataset) if previous_dataset is not None else None
    if digest(items)!=manifest['dataset_hash']:
        if old_items is None or digest(old_items)!=manifest['dataset_hash']:
            raise ValueError('retry: dataset does not match original run; provide its previous dataset for a revision')
    elif old_items is not None:
        recorded={manifest['dataset_hash']} | {r['previous_dataset_hash'] for r in manifest.get('dataset_revisions',[])}
        if digest(old_items) not in recorded:
            raise ValueError('revision: previous dataset is not recorded in this run')
    if manifest['scoring_version']!=SCORING_VERSION:
        raise ValueError('retry: scoring version mismatch')
    selected={i['id']:i for i in items if i['id'] in manifest['ids']}
    requested=ids.split(',')
    if len(set(requested))!=len(requested) or not requested or set(requested)-set(selected):
        raise ValueError('retry: unknown, empty or duplicate IDs')
    if old_items is not None:
        before={i['id']:i for i in old_items};after={i['id']:i for i in items}
        if set(before)!=set(after):
            raise ValueError('revision: sample IDs must remain unchanged')
        changed_inputs=[]
        for sid,item in after.items():
            if item['module']!=before[sid]['module']:
                raise ValueError(f'{sid}: revision cannot change the module')
            if item['module']!='读法':
                if item!=before[sid]:raise ValueError(f'{sid}: non-reading revision is not supported')
            elif model_input(item,None,config.get('parameters',{}))!=model_input(before[sid],None,config.get('parameters',{})):
                changed_inputs.append(sid)
        if set(changed_inputs)-set(requested):
            raise ValueError('revision: --ids must include every changed reading input')
    current=read_predictions(run_dir/'predictions.jsonl',set(selected))
    for sid,item in selected.items():
        record=run_dir/sid/'prediction.json'
        if record.is_file() and load(record)!=current.get(sid):
            raise ValueError(f'{sid}: per-sample prediction differs from aggregate')
    preserved={}
    for sid,prediction in current.items():
        if prediction.get('status')=='ok' and selected[sid]['module']=='读法':
            path=run_dir/prediction['audio_path'];validate_audio(path)
            if file_hash(path)!=prediction['audio_sha256']:
                raise ValueError(f'{sid}: saved successful audio changed')
            preserved[sid]=prediction['audio_sha256']
    pending=[]
    for sid in requested:
        if selected[sid]['module']!='读法':
            raise ValueError(f'{sid}: retry-reading supports reading only')
        status=current.get(sid,{}).get('status')
        if status=='ok':
            saved_input=run_dir/sid/'model_input.json'
            expected=model_input(selected[sid],None,config.get('parameters',{}))
            if old_items is None or (saved_input.is_file() and load(saved_input)==expected):continue
            pending.append(sid)
            continue
        if status not in (None,'call_failed','invalid_output'):
            raise ValueError(f'{sid}: status {status} is not eligible for retry')
        pending.append(sid)
    if not pending:
        return {'retried':0,'message':'Requested samples already have successful predictions; no calls made.'}
    preserved={sid:sha for sid,sha in preserved.items() if sid not in pending}
    name=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    attempt=run_dir/'retry_attempts'/name
    attempt.mkdir(parents=True,exist_ok=False)
    previous=attempt/'previous';previous.mkdir()
    for filename in ('manifest.json','predictions.jsonl','summary.json','reviews.template.json'):
        if (run_dir/filename).is_file():shutil.copy2(run_dir/filename,previous/filename)
    for sid in pending:
        if (run_dir/sid).is_dir():shutil.copytree(run_dir/sid,previous/sid)
    if previous_dataset is not None:
        shutil.copy2(previous_dataset,attempt/'previous_dataset.json')
        shutil.copy2(dataset,attempt/'dataset.json')
    save(attempt/'retry_manifest.json',{'ids':pending,'original_run':str(run_dir.resolve()),
         'original_manifest_sha256':file_hash(previous/'manifest.json'),
         'dataset_hash':digest(items),'config_hash':digest(config)})
    print(f'Retrying {len(pending)} samples; attempt: {attempt}',flush=True)
    # Generation has its own immutable manifest and original failure backups.
    run(dataset,config_path,attempt/'generation',','.join(pending),False)
    generated=read_predictions(attempt/'generation/predictions.jsonl',set(pending))
    for sid,expected_hash in preserved.items():
        if file_hash(run_dir/current[sid]['audio_path'])!=expected_hash:
            raise ValueError(f'{sid}: successful original audio changed during retry')
    for sid in pending:
        fresh=generated[sid]
        if fresh.get('status')=='ok':
            audio=attempt/'generation'/fresh['audio_path'];validate_audio(audio)
            if file_hash(audio)!=fresh['audio_sha256']:
                raise ValueError(f'{sid}: generated audio hash mismatch')
    completed=[]
    for sid in pending:
        fresh=generated[sid];destination=run_dir/sid;destination.mkdir(exist_ok=True)
        generated_folder=attempt/'generation'/sid
        for filename in ('model_input.json','response.json'):
            if (generated_folder/filename).is_file():shutil.copy2(generated_folder/filename,destination/filename)
        if fresh.get('status')=='ok':
            temporary=destination/'output.retry.tmp'
            shutil.copy2(attempt/'generation'/fresh['audio_path'],temporary)
            temporary.replace(destination/'output.wav')
            fresh={**fresh,'audio_path':f'{sid}/output.wav'}
            completed.append(sid)
        atomic_json(destination/'prediction.json',fresh)
        current[sid]=fresh
    rows=[current[sid] for sid in manifest['ids'] if sid in current]
    temporary=run_dir/'predictions.retry.tmp'
    temporary.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in rows),encoding='utf-8')
    temporary.replace(run_dir/'predictions.jsonl')
    history=list(manifest.get('retry_attempts',[]))
    history.append({'path':attempt.relative_to(run_dir).as_posix(),'ids':pending,'successful_ids':completed,
                    'source_manifest':(attempt/'generation/manifest.json').relative_to(run_dir).as_posix()})
    manifest.update(retry_attempts=history,prediction_provenance='original_run_plus_recorded_retry_attempts')
    if old_items is not None:
        revisions=list(manifest.get('dataset_revisions',[]))
        revisions.append({'previous_dataset_hash':digest(old_items),
                          'dataset_hash':digest(items),'replaced_input_ids':changed_inputs,
                          'attempt':attempt.relative_to(run_dir).as_posix()})
        manifest.update(dataset_hash=digest(items),dataset_revisions=revisions)
    atomic_json(run_dir/'manifest.json',manifest)
    atomic_json(run_dir/'summary.json',summarize([score_one(i,current.get(s)) for s,i in selected.items()]))
    reviews=load(run_dir/'reviews.template.json') if (run_dir/'reviews.template.json').is_file() else {}
    refresh=completed if old_items is None else [s for s,p in current.items() if p.get('status')=='ok' and selected[s]['module']=='读法']
    for sid in refresh:
        item=selected[sid]
        reviews[sid]={'binding':review_key(item,current[sid]),'audio_path':current[sid]['audio_path'],
                     'text':item['text'],'allowed_readings':targets(item),
                     'targets':{t:'unknown' for t in targets(item)},'note':''}
    atomic_json(run_dir/'reviews.template.json',reviews)
    result={'retried':len(pending),'successful':len(completed),'successful_ids':completed,
            'remaining_failed_ids':[s for s in manifest['ids'] if current.get(s,{}).get('status')!='ok'],
            'attempt':str(attempt.resolve()),'preserved_successful_audio_count':len(preserved)}
    save(attempt/'merge_result.json',result)
    return result


def main() -> None:
    parser=argparse.ArgumentParser(description='Retry failed reading samples into their original run')
    for name in ('dataset','config','run'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--ids',required=True)
    parser.add_argument('--previous-dataset',type=Path,help='Authorize replacing changed reading inputs from this data version')
    args=parser.parse_args()
    print(json.dumps(retry_reading(args.dataset,args.config,args.run,args.ids,args.previous_dataset),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
