"""GPT adapters for audio tools/QA, with verified reuse of reading predictions."""
import argparse
import base64
import json
import sys
from pathlib import Path
from paraling_bench.adapters import post
from paraling_bench.audio import validate_audio
from .data import file_hash, load
from .gpt_generation import generate, safe_failure


def reject_json_constant(value: str) -> None:
    raise ValueError('nonstandard JSON constant')


def reuse_reading(request: dict, source_run: Path, model: str) -> dict:
    sid=request['id']
    manifest=load(source_run/'manifest.json')
    if manifest['model_id']!=model or sid not in manifest['ids']:
        raise ValueError('reading reuse: model or selected sample mismatch')
    folder=source_run/sid
    if load(folder/'model_input.json')!=request:
        raise ValueError(f'{sid}: reading reuse input differs from original')
    prediction=load(folder/'prediction.json')
    if prediction.get('id')!=sid or prediction.get('status')!='ok':
        raise ValueError(f'{sid}: source reading prediction is not successful')
    audio=source_run/prediction['audio_path']
    validate_audio(audio)
    if file_hash(audio)!=prediction['audio_sha256']:
        raise ValueError(f'{sid}: source reading audio changed')
    return {'status':'ok','audio_path':str(audio.resolve()),
            'imported_from_run':str(source_run.resolve()),
            'source_prediction_sha256':file_hash(folder/'prediction.json'),
            'source_manifest_sha256':file_hash(source_run/'manifest.json')}


def answer_audio(request: dict, model: str, base_url: str, timeout: int) -> dict:
    task=request.get('task')
    if task not in ('tools','qa'):
        raise ValueError('audio answering supports tools and qa only')
    audio=Path(request['audio_path']);validate_audio(audio)
    # Explicit allowlist: no question transcript, gold, source notes or review data.
    content={'instruction':request['instruction']}
    if task=='tools':
        content.update(tools=request['tools'],context=request.get('context',''))
    else:
        content['options']=request['options']
    body={'model':model,'modalities':['text'],'store':False,
          'messages':[{'role':'user','content':[
              {'type':'text','text':json.dumps(content,ensure_ascii=False)},
              {'type':'input_audio','input_audio':{'data':base64.b64encode(audio.read_bytes()).decode(),'format':'wav'}}]}]}
    raw=post(base_url.rstrip('/')+'/chat/completions',body,'OPENAI_API_KEY',timeout)
    message=raw['choices'][0]['message']
    if message.get('refusal'):return {'status':'refused'}
    text=message.get('content')
    result={'status':'ok','raw_text':text,'response_id':raw.get('id'),
            'response_model':raw.get('model'),'usage':raw.get('usage')}
    if task=='qa':
        # Preserve whitespace/case/explanations for the agreed strict A-D scorer.
        result['answer']=text
    else:
        try:
            calls=json.loads(text,parse_constant=reject_json_constant) if isinstance(text,str) else None
        except ValueError:
            calls=None
        result['calls']=calls
        if not isinstance(calls,list):result['parse_error']='tool_output_not_json_array'
    return result


def main() -> None:
    parser=argparse.ArgumentParser(description='GPT main-language reading/tools/QA adapter')
    parser.add_argument('--model',default='gpt-audio-1.5')
    parser.add_argument('--voice',default='alloy')
    parser.add_argument('--base-url',default='https://api.openai.com/v1')
    parser.add_argument('--timeout',type=int,default=180)
    parser.add_argument('--reading-run',type=Path)
    parser.add_argument('--audio-dir',type=Path,default=Path('generated_audio/gpt_reading'))
    args=parser.parse_args()
    try:
        request=json.loads(sys.stdin.buffer.read().decode('utf-8'))
        if request.get('task')=='reading':
            result=(reuse_reading(request,args.reading_run,args.model) if args.reading_run
                    else generate(request,args.model,args.voice,args.audio_dir,args.base_url,args.timeout))
        else:
            result=answer_audio(request,args.model,args.base_url,args.timeout)
    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as error:
        result=safe_failure(error)
    sys.stdout.buffer.write(json.dumps(result,ensure_ascii=False,allow_nan=False).encode('utf-8'))


if __name__=='__main__':
    main()
