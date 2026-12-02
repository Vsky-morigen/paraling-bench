"""Offline scoring. Unscorable samples remain visible in coverage."""
from collections import Counter
from .data import digest, targets, valid_calls

SCORING_VERSION = 'main-language-1.0'
VERDICTS = {'pass', 'fail', 'unknown'}


def review_key(item: dict, prediction: dict) -> str:
    return digest({'item': item, 'prediction': prediction})


def check_review(item: dict, prediction: dict, review: dict) -> None:
    if review.get('binding') != review_key(item,prediction):
        raise ValueError(f"{item['id']}: review belongs to another prediction/dataset")
    if item['module'] == '读法':
        rows = review.get('targets')
        if not isinstance(rows,dict) or set(rows) != set(targets(item)) or any(v not in VERDICTS for v in rows.values()):
            raise ValueError(f"{item['id']}: invalid target review")
    elif review.get('verdict') not in VERDICTS:
        raise ValueError(f"{item['id']}: invalid tool review")


def score_one(item: dict, prediction: dict | None, review: dict | None = None) -> dict:
    result = {k:item[k] for k in ('id','module','category','subcategory')}
    result.update(status='missing', score=None)
    if prediction is None:
        return result
    if prediction.get('status') != 'ok':
        status=prediction.get('status')
        result['status']=status if status in ('call_failed','invalid_output','input_missing','input_invalid','refused') else 'invalid_output'
        return result
    if review is not None:
        check_review(item,prediction,review)
    if item['module'] == '读法':
        if not prediction.get('audio_path') or not prediction.get('audio_sha256'):
            result['status']='invalid_output'
            return result
        decisions = review['targets'] if review else {k:'unknown' for k in targets(item)}
        result['targets']=decisions
        if 'fail' in decisions.values():
            result.update(status='scored', score=0)
        elif all(v=='pass' for v in decisions.values()):
            result.update(status='scored', score=1)
        else:
            result['status']='pending_review'
    elif item['module'] == '知识问答':
        answer = prediction.get('answer')
        if not isinstance(answer,str) or answer not in list('ABCD'):
            result['status']='invalid_output'
        else:
            result.update(status='scored', score=int(answer==item['gold']))
    else:
        calls=prediction.get('calls')
        if not valid_calls(calls,item['tools']):
            result['status']='invalid_output'
            return result
        exact = Counter(digest(c) for c in calls)==Counter(digest(c) for c in item['gold'])
        def without_content(call):
            args=dict(call['arguments'])
            if call['name']=='create_reminder':
                args.pop('content',None)
            return {'name':call['name'],'arguments':args}
        same_other_fields=Counter(digest(without_content(c)) for c in calls)==Counter(digest(without_content(c)) for c in item['gold'])
        if exact:
            result.update(status='scored',score=1)
        elif same_other_fields:
            verdict=review.get('verdict','unknown') if review else 'unknown'
            result.update(status='pending_review' if verdict=='unknown' else 'scored', score=None if verdict=='unknown' else int(verdict=='pass'))
        else:
            result.update(status='scored',score=0)
    return result


def summarize(rows: list[dict]) -> dict:
    def group(values):
        scored=[r for r in values if r['score'] is not None]
        return {'total':len(values),'scored':len(scored),'correct':sum(r['score'] for r in scored),
                'accuracy':sum(r['score'] for r in scored)/len(scored) if scored else None,
                'coverage':len(scored)/len(values) if values else None,
                'complete':len(scored)==len(values),'status_counts':dict(Counter(r['status'] for r in values))}
    return {'scoring_version':SCORING_VERSION,'modules':{m:group([r for r in rows if r['module']==m]) for m in sorted({r['module'] for r in rows})},
            'subcategories':[{'module':m,'category':c,'subcategory':s,**group([r for r in rows if (r['module'],r['category'],r['subcategory'])==(m,c,s)])} for m,c,s in sorted({(r['module'],r['category'],r['subcategory']) for r in rows})],
            'combined_score':None}
