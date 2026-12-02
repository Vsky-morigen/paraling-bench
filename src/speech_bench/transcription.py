"""Gold-free transcription interpretation and deterministic target comparison."""
import re
import unicodedata
from .data import targets

PROTOCOL = 'dual-transcription-arbitration-1.0'


def mode_for(item: dict) -> str:
    return 'pinyin' if item['category']=='多音字消歧' or item['subcategory']=='中文简称' else 'spoken'


def normalize_spoken(text: str) -> str:
    # Preserve symbols/digits: restoring written forms is not evidence of spoken expansion.
    return re.sub(r'[\s，。！？、；：“”‘’（）,.!?;:\'"()]','',unicodedata.normalize('NFKC',text).lower())


def pinyin_tokens(text: str) -> list[str] | None:
    text=unicodedata.normalize('NFKC',text).lower().replace('u:','ü')
    accents={'ā':('a','1'),'á':('a','2'),'ǎ':('a','3'),'à':('a','4'),
             'ē':('e','1'),'é':('e','2'),'ě':('e','3'),'è':('e','4'),
             'ī':('i','1'),'í':('i','2'),'ǐ':('i','3'),'ì':('i','4'),
             'ō':('o','1'),'ó':('o','2'),'ǒ':('o','3'),'ò':('o','4'),
             'ū':('u','1'),'ú':('u','2'),'ǔ':('u','3'),'ù':('u','4'),
             'ǖ':('v','1'),'ǘ':('v','2'),'ǚ':('v','3'),'ǜ':('v','4')}
    tokens=[]
    for part in re.split(r'[\s，。！？、,.!?;；]+',text.strip()):
        if not part:continue
        tone=''; letters=''
        for char in part:
            if char in accents:
                char,t=accents[char]
                if tone and tone!=t:return None
                tone=t
            letters+=char
        letters=letters.replace('ü','v')
        match=re.fullmatch(r'([a-z]+)([0-5]?)',letters)
        if not match:return None
        end=match[2]
        if end and tone and end!=tone:return None
        # Unmarked tone is neutral (5); never erase an explicit tone difference.
        tokens.append(match[1]+('5' if (end or tone) in ('','0') else end or tone))
    return tokens or None


def allowed_values(value) -> list[str]:
    return value if isinstance(value,list) else [v.strip() for v in value.split(' / ')]


def ordinal_context(text: str) -> str:
    """Expand only explicit one-digit ordinals outside the scored span."""
    digits = '零一二三四五六七八九'
    return re.sub(r'第([1-9])(?=版|轮|项|批)',
                  lambda m: '第' + digits[int(m[1])], text)


def context_boundaries(text: str, context: str, left: bool) -> set[int]:
    # Normalize the full context before clipping so an ordinal at the edge survives.
    anchors = {context[-6:] if left else context[:6],
               ordinal_context(context)[-6:] if left else ordinal_context(context)[:6]}
    boundaries = set()
    for anchor in anchors:
        if not anchor:
            continue
        for match in re.finditer('(?=' + re.escape(anchor) + ')', text):
            boundaries.add(match.start() + len(anchor) if left else match.start())
    return boundaries


def locate(item: dict, span: str, transcript: str, mode: str) -> tuple[str | None,str]:
    if re.search(r'unknown|听不清|无法识别',transcript,re.I):return None,'unintelligible'
    if item['text'].count(span)!=1:
        return None,'ambiguous_target_occurrence'
    start=item['text'].index(span)
    if mode=='pinyin':
        observed=pinyin_tokens(transcript)
        # Conservative one-syllable-per-Hanzi alignment, no guessed insertions/deletions.
        hanzi=lambda s:re.findall(r'[\u4e00-\u9fff]',s)
        if observed is None:return None,'invalid_pinyin'
        if len(observed)!=len(hanzi(item['text'])):return None,'alignment_failed'
        offset=len(hanzi(item['text'][:start])); length=len(hanzi(span))
        if length!=len(span):return None,'unsupported_pinyin_target'
        return ' '.join(observed[offset:offset+length]),''
    text=normalize_spoken(transcript)
    before=normalize_spoken(item['text'][:start])
    after=normalize_spoken(item['text'][start+len(span):])
    if before:
        starts=context_boundaries(text,before,True)
        if len(starts)!=1:return None,'alignment_failed'
        a=next(iter(starts))
    else:a=0
    if after:
        ends={v for v in context_boundaries(text,after,False) if v>=a}
        if len(ends)!=1:return None,'alignment_failed'
        z=next(iter(ends))
    else:z=len(text)
    result=text[a:z]
    if result and result==normalize_spoken(span):
        # Any unchanged written target with digits/Latin/symbols may hide normalization.
        if re.search(r'[A-Za-z0-9±≥≤=÷×/²³₁￥¥$%]',span):return None,'non_verbatim'
    return result,''


def compare(item: dict, span: str, response: dict) -> dict:
    if item['subcategory'] in ('英文单词','连续英文短语'):
        return {'verdict':'unknown','observed':None,'reason':'pronunciation_gold_not_ready'}
    mode=mode_for(item)
    allowed=allowed_values(targets(item)[span])
    if mode=='pinyin':
        normalized=[pinyin_tokens(v) for v in allowed]
        if any(v is None for v in normalized):
            return {'verdict':'unknown','observed':None,'reason':'pinyin_gold_not_ready'}
        allowed=[' '.join(v) for v in normalized]
    else:allowed=[normalize_spoken(v) for v in allowed]
    if response.get('status')!='ok':
        return {'verdict':'unknown','observed':None,'reason':response.get('reason','transcription_failed')}
    observed,reason=locate(item,span,response['transcript'],mode)
    if observed is None:return {'verdict':'unknown','observed':None,'reason':reason}
    return {'verdict':'pass' if observed in allowed else 'fail','observed':observed,'reason':'gold_match' if observed in allowed else 'gold_mismatch'}


def resolve(a: dict,b: dict,c: dict | None=None) -> tuple[str,bool]:
    if 'unknown' in (a['verdict'],b['verdict']):return 'unknown',False
    if a['observed']==b['observed'] or a['verdict']==b['verdict']=='pass':return a['verdict'],False
    if c is None:return 'unknown',True
    if c['verdict']=='unknown':return 'unknown',True
    if c['verdict']=='pass' and 'pass' in (a['verdict'],b['verdict']):return 'pass',True
    for other in (a,b):
        if c['observed']==other['observed']:return c['verdict'],True
    return 'unknown',True
