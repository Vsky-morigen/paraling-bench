"""Batch, gold-free transcription adapters sharing existing HTTP tools."""
import argparse
import base64
import contextlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from paraling_bench.adapters import post

PROMPTS={
 'pinyin':'仅根据音频实际发音逐音节转写带声调拼音。不要根据常识或语义纠正发音，不要先还原汉字再注音。每个音节使用数字调1到5，例如yin2 hang2。标点不计音节。听不清写unknown。不要判断对错。仅返回JSON对象：{"transcript":"全句拼音"}。',
 'spoken':'逐字记录实际说出的口语，不根据语义纠错，不补词。数字逐字写为中文口语文字，不使用阿拉伯数字；单位、符号按实际说法记录，不恢复原始数学或型号字符串。听不清写unknown。不判断对错。仅返回JSON对象：{"transcript":"全句实际口语"}。'}


def decode_text(text: str) -> str:
    value=json.loads(text)
    if not isinstance(value,dict) or not isinstance(value.get('transcript'),str) or not value['transcript'].strip():
        raise ValueError('missing transcript')
    return value['transcript']


def transcribe(settings: dict,request: dict,para_model=None) -> dict:
    audio=Path(request['audio_path'])
    if settings['provider'] in ('paraformer','sensevoice'):
        kwargs={'language':'zh','use_itn':False,'batch_size':1} if settings['provider']=='sensevoice' else {}
        raw=para_model.generate(input=str(audio),**kwargs)
        if not raw or any(not isinstance(r.get('text'),str) for r in raw):raise ValueError('invalid ASR result')
        tagged=''.join(r['text'] for r in raw)
        return {'status':'ok','transcript':re.sub(r'<\|[^|]*\|>','',tagged),'raw':raw}
    encoded=base64.b64encode(audio.read_bytes()).decode();prompt=PROMPTS[request['mode']]
    if settings.get('purpose')=='independent_transcription':
        prompt=('请逐段仔细听取整段音频，独立记录实际声音。不要还原预期原句，'
                '不要把不常见的发音改成常见读法。你没有其他转写结果可参考。'+prompt)
    if settings.get('purpose')=='arbitration':
        prompt=('请独立复听本段音频，仔细区分近音、声调、数字顺序和实际口语。'
                '不猜测原文，不根据语义补全或改正。你没有候选答案，仅报告实际听到的内容。'+prompt)
    provider=settings['provider']
    if provider in ('qwen','gpt'):
        part=({'type':'audio_url','audio_url':{'url':'data:audio/wav;base64,'+encoded}} if provider=='qwen'
              else {'type':'input_audio','input_audio':{'data':encoded,'format':'wav'}})
        body={'model':settings['model'],'messages':[{'role':'user','content':[{'type':'text','text':prompt},part]}],
              'temperature':settings.get('temperature',0),'max_tokens':settings.get('max_tokens',4096)}
        if provider=='gpt':body.update(modalities=['text'],store=False)
        raw=post(settings['base_url'].rstrip('/')+'/chat/completions',body,settings.get('api_key_env',''),settings.get('timeout_s',180))
        text=raw['choices'][0]['message']['content']
    elif provider=='gemini':
        key=os.environ.get(settings.get('api_key_env','GEMINI_API_KEY'))
        if not key:raise ValueError('missing Gemini key environment variable')
        body={'contents':[{'role':'user','parts':[{'text':prompt},{'inlineData':{'mimeType':'audio/wav','data':encoded}}]}],
              'generationConfig':{'temperature':0,'responseMimeType':'application/json'}}
        url=settings['base_url'].rstrip('/')+'/models/'+settings['model']+':generateContent'
        req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json','x-goog-api-key':key})
        with urllib.request.urlopen(req,timeout=settings.get('timeout_s',180)) as response:raw=json.load(response)
        text=''.join(p.get('text','') for p in raw['candidates'][0]['content']['parts'] if not p.get('thought'))
    else:raise ValueError('unknown transcription provider')
    return {'status':'ok','transcript':decode_text(text),'raw':raw}


def transcribe_with_retry(settings: dict, request: dict, para_model=None) -> dict:
    """Retry a transient transport failure once; retain per-attempt evidence."""
    errors=[]
    for attempt in range(2):
        try:
            row=transcribe(settings,request,para_model)
            return {**row,'attempt_errors':errors}
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as exc:
            errors.append({'attempt':attempt+1,'error_type':type(exc).__name__})
            retry=isinstance(exc,OSError) and not (isinstance(exc,urllib.error.HTTPError) and exc.code<500 and exc.code!=429)
            if not retry or attempt==1:
                return {'status':'failed','reason':type(exc).__name__,'attempt_errors':errors}
    raise AssertionError('unreachable')


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('settings',type=Path);parser.add_argument('role',choices=['sense','primary','qwen','gpt','para','arbitrator','gemini'])
    args=parser.parse_args();settings=json.loads(args.settings.read_text(encoding='utf-8-sig'))[args.role]
    request=json.load(sys.stdin.buffer);rows=[]
    with contextlib.redirect_stdout(sys.stderr):
        model=None
        if settings['provider'] in ('paraformer','sensevoice'):
            from funasr import AutoModel
            model=AutoModel(model=settings.get('model_path',settings['model']),device=settings.get('device','cpu'),disable_update=True)
        for item in request['items']:
            row=transcribe_with_retry(settings,item,model)
            rows.append({'id':item['id'],**row})
    sys.stdout.buffer.write(json.dumps({'results':rows},ensure_ascii=False,allow_nan=False).encode('utf-8'))


if __name__=='__main__':main()
