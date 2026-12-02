"""Run command adapters and persist predictions separately from scoring."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from paraling_bench.audio import validate_audio
from paraling_bench.cli import call
from .data import MODULES, digest, file_hash, load, model_input, read_bank, save, targets
from .scoring import SCORING_VERSION, review_key, score_one, summarize


def source_version() -> dict:
    root=Path(__file__).resolve().parents[2]
    paths=list(Path(__file__).parent.glob('*.py'))+[root/'src/paraling_bench/cli.py',root/'src/paraling_bench/audio.py',root/'src/paraling_bench/adapters.py']
    try:
        git=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True,timeout=5)
        commit=git.stdout.strip() if git.returncode==0 else None
    except (OSError,subprocess.TimeoutExpired):
        commit=None
    return {'git_commit':commit,'source_hash':digest({str(p.relative_to(root)):file_hash(p) for p in paths})}


def read_predictions(path: Path, ids: set[str]) -> dict:
    result={}
    for line_number,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():
            continue
        row=json.loads(line)
        sid=row.get('id') if isinstance(row,dict) else None
        if sid not in ids or sid in result:
            raise ValueError(f'predictions line {line_number}: unknown or duplicate ID {sid}')
        result[sid]=row
    return result


def score_run(dataset: Path, run_dir: Path, output: Path, review_path: Path | None) -> dict:
    items=read_bank(dataset)
    manifest=load(run_dir/'manifest.json')
    if manifest['dataset_hash']!=digest(items) or manifest['scoring_version']!=SCORING_VERSION:
        raise ValueError('score: data or scoring version mismatch')
    selected={i['id']:i for i in items if i['id'] in manifest['ids']}
    if len(selected)!=len(manifest['ids']):
        raise ValueError('score: invalid selected IDs')
    predictions=read_predictions(run_dir/'predictions.jsonl',set(selected))
    reviews=load(review_path) if review_path else {}
    if not isinstance(reviews,dict) or set(reviews)-set(selected):
        raise ValueError('score: unknown review IDs')
    rows=[]
    for sid,item in selected.items():
        prediction=predictions.get(sid)
        if prediction and item['module']=='读法' and prediction.get('status')=='ok':
            audio=run_dir/prediction['audio_path']
            if not audio.is_file() or file_hash(audio)!=prediction['audio_sha256']:
                raise ValueError(f'{sid}: saved prediction audio missing or changed')
        if sid in reviews and (prediction is None or prediction.get('status')!='ok'):
            raise ValueError(f'{sid}: cannot review missing/failed prediction')
        rows.append(score_one(item,prediction,reviews.get(sid)))
    report=summarize(rows)
    output.mkdir(parents=True,exist_ok=False)
    save(output/'summary.json',report)
    save(output/'manifest.json',{'source_run':str(run_dir.resolve()),'dataset_hash':manifest['dataset_hash'],
         'predictions_sha256':file_hash(run_dir/'predictions.jsonl'),'review_sha256':file_hash(review_path) if review_path else None,
         'scoring_version':SCORING_VERSION,**source_version()})
    (output/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    return report


def run(dataset: Path, config_path: Path, output: Path, ids: str | None, resume: bool) -> None:
    items=read_bank(dataset)
    config=load(config_path)
    if not isinstance(config.get('model_id'),str) or not config['model_id'].strip():
        raise ValueError('config: model_id is required')
    selected_ids=ids.split(',') if ids else [i['id'] for i in items]
    if len(set(selected_ids))!=len(selected_ids) or set(selected_ids)-{i['id'] for i in items} or not selected_ids:
        raise ValueError('run: unknown, duplicate or empty selection')
    selected=[i for i in items if i['id'] in selected_ids]
    commands=config.get('commands',{})
    for task in {MODULES[i['module']] for i in selected}:
        cmd=commands.get(task)
        if not isinstance(cmd,list) or not cmd or any(not isinstance(v,str) for v in cmd):
            raise ValueError(f'config: commands.{task} must be a command array')
    input_dir=Path(config.get('input_audio_dir','input_audio'))
    if not input_dir.is_absolute():
        input_dir=config_path.resolve().parent/input_dir
    inputs={i['id']:input_dir/(i['id']+'.wav') for i in selected if i['module']!='读法'}
    manifest={'dataset_hash':digest(items),'config_hash':digest(config),'model_id':config['model_id'],
              'ids':[i['id'] for i in selected], 'scoring_version':SCORING_VERSION,
              'input_audio_hashes':{sid:file_hash(p) if p.is_file() else None for sid,p in inputs.items()},
              'simulation':config.get('simulation',False),'parameters':config.get('parameters',{}),
              'external_service_reproducibility':'External services and stochastic generation may vary.',**source_version()}
    if output.exists():
        if not resume or not (output/'manifest.json').is_file() or load(output/'manifest.json')!=manifest:
            raise ValueError('run: existing directory or resume configuration/data/audio/code mismatch')
    else:
        output.mkdir(parents=True)
        save(output/'manifest.json',manifest)
    predictions=[]
    for item in selected:
        sid=item['id']; folder=output/sid; folder.mkdir(exist_ok=True)
        record=folder/'prediction.json'
        if record.exists():
            prediction=load(record)
            if prediction.get('id')!=sid:
                raise ValueError(f'{sid}: corrupt saved prediction')
            if item['module']=='读法' and prediction.get('status')=='ok':
                audio=output/prediction['audio_path']
                if not audio.is_file() or file_hash(audio)!=prediction['audio_sha256']:
                    raise ValueError(f'{sid}: saved audio changed')
            predictions.append(prediction)
            continue
        prediction={'id':sid,'status':'ok'}
        audio=inputs.get(sid)
        if audio is not None:
            if not audio.is_file():
                prediction.update(status='input_missing',stage='input',reason='question WAV missing')
            else:
                try:
                    validate_audio(audio)
                except (OSError,ValueError) as exc:
                    prediction.update(status='input_invalid',stage='input',reason=type(exc).__name__)
        if prediction['status']=='ok':
            payload=model_input(item,audio,config.get('parameters',{}))
            save(folder/'model_input.json',payload)
            try:
                raw=call(commands[MODULES[item['module']]],payload,config.get('timeout_s',180))
            except (OSError,RuntimeError,ValueError,subprocess.TimeoutExpired) as exc:
                prediction.update(status='call_failed',stage='model',reason=type(exc).__name__)
            else:
                save(folder/'response.json',raw)
                if raw.get('status')=='refused':
                    prediction['status']='refused'
                elif raw.get('status')=='call_failed':
                    prediction.update(status='call_failed',stage='model',reason=raw.get('reason','adapter_failed'))
                    prediction['error']={k:raw[k] for k in ('http_status','api_code','api_type','api_param','network_reason','audio_reason') if k in raw}
                elif raw.get('status')!='ok':
                    prediction['status']='invalid_output'
                elif item['module']=='读法':
                    try:
                        source=Path(raw['audio_path'])
                        validate_audio(source)
                        dest=folder/'output.wav'
                        if source.resolve()!=dest.resolve():
                            shutil.copyfile(source,dest)
                        prediction.update(audio_path=f'{sid}/output.wav',audio_sha256=file_hash(dest))
                    except (KeyError,TypeError,OSError,ValueError) as exc:
                        prediction.update(status='invalid_output',stage='audio',reason=type(exc).__name__)
                elif item['module']=='知识问答':
                    prediction['answer']=raw.get('answer')
                else:
                    prediction['calls']=raw.get('calls')
        save(record,prediction)
        predictions.append(prediction)
        # Persist after each sample; interrupted runs can be resumed.
        (output/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in predictions),encoding='utf-8')
    (output/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in predictions),encoding='utf-8')
    reviews={}
    for item,prediction in zip(selected,predictions):
        result=score_one(item,prediction)
        if result['status']=='pending_review':
            entry={'binding':review_key(item,prediction),'note':''}
            if item['module']=='读法':
                entry.update(audio_path=prediction['audio_path'],text=item['text'],allowed_readings=targets(item),targets={t:'unknown' for t in targets(item)})
            else:
                entry.update(request=item['text'],expected=item['gold'],actual=prediction['calls'],verdict='unknown')
            reviews[item['id']]=entry
    if not (output/'reviews.template.json').exists():
        save(output/'reviews.template.json',reviews)
    save(output/'summary.json',summarize([score_one(i,p) for i,p in zip(selected,predictions)]))
