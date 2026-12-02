"""Generate evaluated reading audio through GPT Audio; never read gold fields."""
import argparse
import base64
import json
import os
import re
import struct
import sys
import urllib.error
import uuid
from pathlib import Path
from paraling_bench.adapters import post
from paraling_bench.audio import InvalidAudio, validate_audio


def normalize_streaming_wav(data: bytes) -> tuple[bytes, bool]:
    """Finalize only the observed 44-byte PCM16 WAV with two stream sentinels.

    Keep strict validation elsewhere: this must not hide ordinary RIFF corruption.
    No waveform bytes, sample rate or channel data are changed.
    """
    if len(data)<44 or data[:4]!=b'RIFF' or data[8:12]!=b'WAVE':
        return data,False
    if (data[12:16]!=b'fmt ' or struct.unpack_from('<I',data,16)[0]!=16
            or data[36:40]!=b'data'):
        return data,False
    riff_size=struct.unpack_from('<I',data,4)[0]
    audio_size=struct.unpack_from('<I',data,40)[0]
    if riff_size!=0xffffffff or audio_size!=0xffffffff:
        return data,False
    tag,channels,rate,byte_rate,align,bits=struct.unpack_from('<HHIIHH',data,20)
    if (tag!=1 or bits!=16 or channels<1 or rate<1 or align!=channels*2
            or byte_rate!=rate*align or not data[44:] or (len(data)-44)%align):
        raise InvalidAudio('invalid_streaming_pcm_frames')
    if len(data)-8>=0xffffffff:
        raise InvalidAudio('streaming_wav_too_large')
    result=bytearray(data)
    struct.pack_into('<I',result,4,len(data)-8)
    struct.pack_into('<I',result,40,len(data)-44)
    return bytes(result),True


def repair_file(source: Path, output_dir: Path) -> dict:
    original=source.read_bytes()
    normalized,changed=normalize_streaming_wav(original)
    output_dir.mkdir(parents=True,exist_ok=True)
    destination=output_dir/(source.stem+'.normalized.wav')
    if destination.resolve()==source.resolve():
        raise ValueError('repair must preserve the original file')
    if destination.exists():
        if destination.read_bytes()!=normalized:
            raise ValueError('repair destination already contains different audio')
    else:
        with destination.open('xb') as stream:
            stream.write(normalized)
    meta=validate_audio(destination)
    return {'status':'ok','audio_path':str(destination.resolve()),
            'original_audio_path':str(source.resolve()),'audio_header_normalized':changed,'audio_metadata':meta}


def safe_failure(error: Exception) -> dict:
    """Report bounded diagnostic fields, never the raw response or credentials."""
    result = {'status': 'call_failed', 'reason': type(error).__name__}
    if isinstance(error, urllib.error.HTTPError):
        result['http_status'] = error.code
        try:
            with error:
                details = json.loads(error.read(65536)).get('error', {})
            for field in ('code', 'type', 'param'):
                value = details.get(field)
                if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.\[\]-]{1,100}', value):
                    # A service must not be able to echo a credential into logs.
                    key = os.environ.get('OPENAI_API_KEY', '')
                    if not value.startswith('sk-') and not (key and key in value):
                        result['api_' + field] = value
        except (ValueError, AttributeError, OSError):
            pass  # HTTP status remains available for non-JSON error pages.
    elif isinstance(error, urllib.error.URLError):
        result['network_reason'] = type(error.reason).__name__
    elif isinstance(error, InvalidAudio):
        code=str(error)
        if re.fullmatch(r'[a-z_]{1,100}',code):
            result['audio_reason']=code
    elif not os.environ.get('OPENAI_API_KEY'):
        result['reason'] = 'missing_api_key'
    return result


def generate(request: dict, model: str, voice: str, output_dir: Path,
             base_url: str = 'https://api.openai.com/v1', timeout: int = 180) -> dict:
    if request.get('task') != 'reading':
        raise ValueError('GPT reading adapter only accepts task=reading')
    if not isinstance(request.get('text'), str) or not request['text'].strip():
        raise ValueError('reading text is required')
    # Only these model-visible fields enter the request, even if extra fields arrive.
    content = {'text': request['text'], 'instruction': request.get('instruction', ''),
               'context': request.get('context', '')}
    body = {'model': model, 'modalities': ['text', 'audio'], 'store': False,
            'audio': {'voice': voice, 'format': 'wav'},
            'messages': [{'role': 'system', 'content':
                '请执行朗读任务，只朗读用户JSON中text字段的文本。instruction和context仅作要求或背景，不要读出。不要解释或补充内容。'},
                {'role': 'user', 'content': json.dumps(content, ensure_ascii=False)}]}
    raw = post(base_url.rstrip('/') + '/chat/completions', body, 'OPENAI_API_KEY', timeout)
    message = raw['choices'][0]['message']
    if message.get('refusal'):
        return {'status': 'refused'}
    audio = message.get('audio')
    if not isinstance(audio, dict) or not isinstance(audio.get('data'), str):
        raise ValueError('GPT response missing WAV audio')
    data = base64.b64decode(audio['data'], validate=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / (uuid.uuid4().hex + '.wav')
    with path.open('xb') as stream:
        stream.write(data)
    _,needs_repair=normalize_streaming_wav(data)
    if needs_repair:
        audio_result=repair_file(path,output_dir)
    else:
        audio_result={'status':'ok','audio_path':str(path.resolve()),'audio_header_normalized':False,
                      'audio_metadata':validate_audio(path)}
    return {**audio_result,
            'response_id': raw.get('id'), 'response_model': raw.get('model'),
            'generated_transcript': audio.get('transcript'), 'usage': raw.get('usage')}


def main() -> None:
    parser = argparse.ArgumentParser(description='GPT Audio reading generation adapter')
    parser.add_argument('--model', default='gpt-audio-1.5')
    parser.add_argument('--voice', default='alloy')
    parser.add_argument('--base-url', default='https://api.openai.com/v1')
    parser.add_argument('--audio-dir', type=Path, default=Path('generated_audio/gpt_reading'))
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--repair-wav',type=Path,help='Repair a saved WAV locally; makes no API call')
    args = parser.parse_args()
    try:
        if args.repair_wav:
            result=repair_file(args.repair_wav,args.audio_dir)
        else:
            request = json.loads(sys.stdin.buffer.read().decode('utf-8'))
            result = generate(request, args.model, args.voice, args.audio_dir, args.base_url, args.timeout)
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        result = safe_failure(error)
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode('utf-8'))


if __name__ == '__main__':
    main()
