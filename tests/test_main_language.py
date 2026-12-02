import copy
import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from speech_bench.data import load, save, read_bank, model_input, targets
from speech_bench.scoring import score_one, summarize, review_key
from speech_bench.runner import run, score_run, read_predictions

DATA=Path(__file__).resolve().parents[1]/'data/main_language/questions.json'


def wav(path):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'))
        f.writeframes(b''.join(struct.pack('<h',int(10000*math.sin(i/8))) for i in range(1600)))


class MainLanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=read_bank(DATA)
        cls.by_id={i['id']:i for i in cls.bank}

    def test_bank_and_removed_ids(self):
        self.assertEqual(len(self.bank),227)
        self.assertFalse({'R052','R053','Q030'} & set(self.by_id))

    def test_no_gold_or_question_transcript_in_audio_inputs(self):
        for sid in ('Q001','T001'):
            item=copy.deepcopy(self.by_id[sid]); item['text']='SECRET TRANSCRIPT'
            payload=model_input(item,Path('test.wav'),{})
            self.assertNotIn('SECRET TRANSCRIPT',json.dumps(payload))
            self.assertFalse({'gold','source','target','review_comment','text'} & set(payload))
        payload=model_input(self.by_id['R001'],None,{})
        self.assertIn('text',payload); self.assertNotIn('gold',payload)

    def test_qa_strict_and_coverage(self):
        item=self.by_id['Q001']
        good=score_one(item,{'id':item['id'],'status':'ok','answer':item['gold']})
        bad=score_one(item,{'status':'ok','answer':'答案是A'})
        missing=score_one(item,None)
        self.assertEqual(good['score'],1)
        self.assertEqual(bad['status'],'invalid_output')
        group=summarize([good,bad,missing])['modules']['知识问答']
        self.assertEqual(group['accuracy'],1)
        self.assertEqual(group['coverage'],1/3)
        self.assertFalse(group['complete'])

    def test_tools_order_duplicates_types(self):
        item=self.by_id['T007']; calls=copy.deepcopy(item['gold'])
        self.assertEqual(score_one(item,{'status':'ok','calls':calls[::-1]})['score'],1)
        self.assertEqual(score_one(item,{'status':'ok','calls':calls+[calls[0]]})['score'],0)
        item=self.by_id['T001']; calls=copy.deepcopy(item['gold']); calls[0]['arguments']['temperature']=True
        self.assertEqual(score_one(item,{'status':'ok','calls':calls})['status'],'invalid_output')
        self.assertEqual(score_one(self.by_id['T029'],{'status':'ok','calls':[]})['score'],1)

    def test_semantic_reminder_review_only_when_other_fields_match(self):
        item=self.by_id['T015']; calls=copy.deepcopy(item['gold']); calls[0]['arguments']['content']='参加会议'
        prediction={'status':'ok','calls':calls}
        self.assertEqual(score_one(item,prediction)['status'],'pending_review')
        review={'binding':review_key(item,prediction),'verdict':'pass'}
        self.assertEqual(score_one(item,prediction,review)['score'],1)
        calls[0]['arguments']['date']='2099-01-01'
        self.assertEqual(score_one(item,prediction)['score'],0)
        with self.assertRaises(ValueError): score_one(item,prediction,review)

    def test_reading_targets_unknown_and_fail(self):
        item=self.by_id['R001']; prediction={'status':'ok','audio_path':'R001.wav','audio_sha256':'x'}
        review={'binding':review_key(item,prediction),'targets':{t:'unknown' for t in targets(item)}}
        self.assertIsNone(score_one(item,prediction,review)['score'])
        review['targets']={t:'pass' for t in targets(item)}
        self.assertEqual(score_one(item,prediction,review)['score'],1)
        review['targets']={t:'fail' for t in targets(item)}
        self.assertEqual(score_one(item,prediction,review)['score'],0)

    def test_duplicate_and_unknown_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'predictions.jsonl'
            for text in ['{"id":"a"}\n{"id":"a"}', '{"id":"unknown"}']:
                p.write_text(text,encoding='utf-8')
                with self.assertRaises(ValueError): read_predictions(p,{'a'})

    def test_offline_run_resume_score_and_audio_binding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); dataset=root/'bank.json'; config=root/'config.json'
            save(dataset,[self.by_id[s] for s in ('R001','T029','Q001')])
            for sid in ('T029','Q001','generated'): wav(root/(sid+'.wav'))
            save(config,{'model_id':'mock','simulation':True,'input_audio_dir':str(root),
                         'commands':{t:['mock'] for t in ('reading','tools','qa')}})
            def adapter(command,payload,timeout):
                if payload['task']=='reading':return {'status':'ok','audio_path':str(root/'generated.wav')}
                if payload['task']=='tools':return {'status':'ok','calls':[]}
                return {'status':'ok','answer':self.by_id['Q001']['gold']}
            output=root/'run'
            with patch('speech_bench.runner.call',side_effect=adapter) as mock:
                run(dataset,config,output,None,False)
                self.assertEqual(mock.call_count,3)
                run(dataset,config,output,None,True)
                self.assertEqual(mock.call_count,3)
            reviews=load(output/'reviews.template.json')
            reviews['R001']['targets']={t:'pass' for t in targets(self.by_id['R001'])}
            save(root/'reviews.json',reviews)
            with patch('speech_bench.runner.call',side_effect=AssertionError('offline only')):
                report=score_run(dataset,output,root/'score',root/'reviews.json')
            self.assertTrue(all(m['accuracy']==1 and m['coverage']==1 for m in report['modules'].values()))
            with self.assertRaises(FileExistsError):score_run(dataset,output,root/'score',root/'reviews.json')
            (output/'R001/output.wav').write_bytes(b'changed')
            with self.assertRaises(ValueError):score_run(dataset,output,root/'score2',root/'reviews.json')

    def test_missing_audio_is_visible(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); save(root/'bank.json',[self.by_id['T001']])
            save(root/'config.json',{'model_id':'mock','commands':{'tools':['mock']},'input_audio_dir':str(root)})
            with patch('speech_bench.runner.call',side_effect=AssertionError('must not call')):
                run(root/'bank.json',root/'config.json',root/'run',None,False)
            self.assertEqual(load(root/'run/summary.json')['modules']['工具任务']['status_counts'],{'input_missing':1})

    def test_invalid_dataset_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.json'
            save(p,[self.by_id['R001'],self.by_id['R001']])
            with self.assertRaises(ValueError):read_bank(p)


if __name__=='__main__': unittest.main()
