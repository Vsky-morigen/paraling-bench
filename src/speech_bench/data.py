"""Main-language dataset validation and gold-free model inputs."""
import hashlib
import json
import re
from pathlib import Path

MODULES = {'读法': 'reading', '工具任务': 'tools', '知识问答': 'qa'}


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets(item: dict) -> dict:
    """One check per annotated span; alternatives do not create extra checks."""
    return item['gold'] if isinstance(item['gold'], dict) else {item['target']: item['gold']}


def valid_calls(calls, schemas: list[dict]) -> bool:
    if not isinstance(calls, list):
        return False
    definitions = {tool['name']: tool for tool in schemas}
    for call in calls:
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            return False
        if not isinstance(call['name'], str) or call['name'] not in definitions or not isinstance(call['arguments'], dict):
            return False
        spec = definitions[call['name']]['parameters']
        args = call['arguments']
        if not set(spec['required']) <= set(args) or set(args) - set(spec['properties']):
            return False
        for key, value in args.items():
            typ = spec['properties'][key]['type']
            if not {'string': isinstance(value, str), 'boolean': type(value) is bool,
                    'integer': type(value) is int, 'number': type(value) in (int, float)}.get(typ, False):
                return False
            if typ == 'number':
                import math
                if not math.isfinite(value):
                    return False
    return True


def read_bank(path: Path) -> list[dict]:
    items = load(path)
    if not isinstance(items, list) or not items:
        raise ValueError('dataset: expected a nonempty JSON array')
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('dataset: each sample must be an object')
        sid = item.get('id')
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', sid) or sid in seen:
            raise ValueError(f'{sid}: invalid or duplicate ID')
        seen.add(sid)
        for key in ['module', 'category', 'subcategory', 'text', 'source', 'source_id', 'license']:
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f'{sid}: missing {key}')
        if item['module'] not in MODULES or 'gold' not in item:
            raise ValueError(f'{sid}: invalid module or missing gold')
        if item['module'] == '知识问答':
            options = item.get('options')
            if not isinstance(options, list) or len(options) != 4 or any(not isinstance(x,str) or not x.strip() for x in options) or len(set(options)) != 4 or item['gold'] not in list('ABCD'):
                raise ValueError(f'{sid}: invalid options/answer')
        elif item['module'] == '工具任务':
            if not isinstance(item.get('model_output_instructions'),str) or not item['model_output_instructions']:
                raise ValueError(f'{sid}: missing model output instructions')
            schemas = item.get('tools')
            if not isinstance(schemas, list) or not schemas:
                raise ValueError(f'{sid}: missing tool schemas')
            try:
                names = [s['name'] for s in schemas]
                assert len(names) == len(set(names))
                for s in schemas:
                    assert isinstance(s['description'], str)
                    p = s['parameters']
                    assert p['type'] == 'object' and p['additionalProperties'] is False
                    assert set(p['required']) <= set(p['properties'])
                    assert all(v['type'] in ('string','boolean','number','integer') for v in p['properties'].values())
                assert valid_calls(item['gold'], schemas)
            except (KeyError, TypeError, AssertionError) as exc:
                raise ValueError(f'{sid}: invalid tool schema or gold') from exc
        else:
            if not isinstance(item.get('target'), str) or not item['target']:
                raise ValueError(f'{sid}: missing reading target')
            gold = item['gold']
            if not isinstance(gold, (str, dict)) or not gold:
                raise ValueError(f'{sid}: invalid reading gold')
            for span, allowed in targets(item).items():
                if not span or span not in item['text'] or not allowed or not isinstance(allowed, (str,list)) or (isinstance(allowed,list) and any(not isinstance(v,str) or not v for v in allowed)):
                    raise ValueError(f'{sid}: invalid target {span}')
    return items


def model_input(item: dict, audio_path: Path | None, parameters: dict) -> dict:
    """Only this allowlist may reach the evaluated model."""
    task = MODULES[item['module']]
    payload = {'id': item['id'], 'task': task, 'parameters': parameters}
    if task == 'reading':
        payload.update(text=item['text'], instruction='请朗读给定文本，只返回语音。', context=item.get('context',''))
    else:
        if audio_path is None:
            raise ValueError(f"{item['id']}: input audio required")
        payload['audio_path'] = str(audio_path.resolve())
        if task == 'qa':
            payload.update(options=dict(zip('ABCD',item['options'])), instruction='听问题，从四个文本选项中选择，仅输出A、B、C或D。')
        else:
            payload.update(tools=item['tools'], context=item.get('context',''), instruction=item['model_output_instructions'])
    return payload
