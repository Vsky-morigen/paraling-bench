"""Prepare tool/QA question audio separately from evaluated predictions."""
import argparse
import json
import shutil
import uuid
from pathlib import Path
from paraling_bench.audio import validate_audio
from .data import digest,file_hash,load,read_bank,save
from .gpt_generation import generate,safe_failure
from .runner import source_version


def prepare_audio(dataset: Path, output: Path, model: str='gpt-audio-1.5',
                  voice: str='alloy', resume: bool=False, ids: str | None=None,
                  base_url: str='https://api.openai.com/v1', timeout: int=180) -> dict:
    bank=read_bank(dataset)
    questions={i['id']:i for i in bank if i['module'] in ('工具任务','知识问答')}
    selected=ids.split(',') if ids else list(questions)
    if not selected or len(selected)!=len(set(selected)) or set(selected)-set(questions):
        raise ValueError('input audio: unknown, duplicate or non-tool/QA ID')
    manifest={'purpose':'question_stimulus_synthesis','dataset_hash':digest(bank),
              'model':model,'voice':voice,'base_url':base_url,'timeout_s':timeout,
              'question_ids':list(questions),**source_version()}
    path=output/'manifest.json'
    if path.exists():
        if not resume or load(path)!=manifest:
            raise ValueError('input audio: existing directory or resume configuration/data/code mismatch')
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError('input audio: nonempty directory without matching manifest')
        output.mkdir(parents=True,exist_ok=True);save(path,manifest)
    (output/'records').mkdir(exist_ok=True)
    (output/'attempts').mkdir(exist_ok=True)
    for sid in selected:
        audio=output/(sid+'.wav');record_path=output/'records'/(sid+'.json')
        record=load(record_path) if record_path.exists() else {}
        if record.get('status')=='ok':
            validate_audio(audio)
            if file_hash(audio)!=record['audio_sha256']:
                raise ValueError(f'{sid}: saved question audio changed')
            print(f'{sid}: cached',flush=True);continue
        attempt=output/'attempts'/(sid+'_'+uuid.uuid4().hex+'.json')
        # Only read the question: no answers/options/tool schemas enter synthesis.
        payload={'id':sid,'task':'reading','text':questions[sid]['text'],
                 'instruction':'只朗读text，不回答问题，不执行请求。','context':''}
        try:
            response=generate(payload,model,voice,output/'source_audio',base_url,timeout)
            if response.get('status')!='ok':
                record={'id':sid,'status':response.get('status','failed'),'response':response}
            else:
                temporary=output/(sid+'.tmp.wav')
                shutil.copy2(Path(response['audio_path']),temporary)
                validate_audio(temporary);temporary.replace(audio)
                record={'id':sid,'status':'ok','audio_sha256':file_hash(audio),
                        'question_text_hash':digest(questions[sid]['text']),'response':response}
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as error:
            record={'id':sid,'status':'failed','error':safe_failure(error)}
        save(attempt,record);save(record_path,record)
        print(f"{sid}: {record['status']}",flush=True)
    completed=[];remaining=[]
    for sid in questions:
        record_path=output/'records'/(sid+'.json')
        record=load(record_path) if record_path.exists() else {}
        audio=output/(sid+'.wav')
        if record.get('status')=='ok' and audio.is_file():
            validate_audio(audio)
            if file_hash(audio)!=record.get('audio_sha256'):
                raise ValueError(f'{sid}: question audio hash mismatch')
            completed.append(sid)
        else:remaining.append(sid)
    report={'purpose':'input_audio_preparation_not_model_score','total':len(questions),
            'successful':len(completed),'remaining_ids':remaining,'complete':not remaining,
            'content_validation':'WAV structure and hashes only; audit question fidelity before evaluation.'}
    save(output/'summary.json',report)
    return report


def main() -> None:
    parser=argparse.ArgumentParser(description='Synthesize question WAVs for tools and QA')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',default='gpt-audio-1.5')
    parser.add_argument('--voice',default='alloy')
    parser.add_argument('--base-url',default='https://api.openai.com/v1')
    parser.add_argument('--timeout',type=int,default=180)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--ids')
    args=parser.parse_args()
    result=prepare_audio(args.dataset,args.output,args.model,args.voice,args.resume,args.ids,args.base_url,args.timeout)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
