import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from speech_bench.data import load,save
from speech_bench.runner import run,score_run
from speech_bench.judging import judge_run,collect
from speech_bench.transcription import compare,resolve,pinyin_tokens
from speech_bench.transcription_adapters import transcribe,decode_text,transcribe_with_retry
from test_main_language import DATA,wav


class DualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.bank={r['id']:r for r in load(DATA)}

    def test_pinyin_tones_and_alignment(self):
        item=self.bank['R061']
        self.assertEqual(pinyin_tokens('yín háng'),['yin2','hang2'])
        self.assertEqual(pinyin_tokens('lü4 lv4 lu:4'),['lv4']*3)
        correct='zhe4 jia1 yin2 hang2 jin1 tian1 zheng4 chang2 ying2 ye4'
        self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':correct})['verdict'],'pass')
        self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':correct.replace('hang2','xing2')})['verdict'],'fail')
        self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':'yin2 hang2'})['reason'],'alignment_failed')
        self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':correct.replace('hang2','unknown')})['verdict'],'unknown')

    def test_spoken_expansion_and_nonverbatim(self):
        item=self.bank['R001']
        for text,verdict in [('本次共有一万零八人报名。','pass'),('本次共有一千零八人报名。','fail'),(item['text'],'unknown')]:
            self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':text})['verdict'],verdict)
        item=self.bank['R045']
        text=item['text'].replace('80km/h','八十千米每小时')
        self.assertEqual(compare(item,'80km/h',{'status':'ok','transcript':text})['verdict'],'pass')

    def test_consensus_and_arbitration_rules(self):
        def v(text,verdict):return {'observed':text,'verdict':verdict}
        a=v('x','pass');b=v('y','fail')
        self.assertEqual(resolve(a,b),('unknown',True))
        self.assertEqual(resolve(a,b,v('x','pass')),('pass',True))
        self.assertEqual(resolve(a,b,v('y','fail')),('fail',True))
        self.assertEqual(resolve(a,b,v('z','fail')),('unknown',True))
        self.assertEqual(resolve(a,v('z','pass')),('pass',False))
        self.assertEqual(resolve(b,v('z','fail')),('unknown',True))
        self.assertEqual(resolve(a,v(None,'unknown')),('unknown',False))

    def test_unknown_gold_and_english(self):
        for sid in ('R086','R092'):
            item=self.bank[sid]
            self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':'test'})['verdict'],'unknown')

    def test_transport_retry_preserves_attempts(self):
        with patch('speech_bench.transcription_adapters.transcribe',side_effect=[OSError('offline'),{'status':'ok','transcript':'test'}]) as mock:
            result=transcribe_with_retry({}, {})
        self.assertEqual(mock.call_count,2)
        self.assertEqual(result['attempt_errors'],[{'attempt':1,'error_type':'OSError'}])
        with patch('speech_bench.transcription_adapters.transcribe',side_effect=ValueError('bad JSON')) as mock:
            self.assertEqual(transcribe_with_retry({}, {})['status'],'failed')
        self.assertEqual(mock.call_count,1)

    def test_unready_gold_skips_all_transcribers(self):
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);save(b/'bank.json',[self.bank['R086'],self.bank['R092']]);wav(b/'audio.wav')
            config={'model_id':'mock','commands':{'reading':['model']},'transcribers':{r:{'model':r,'command':[r]} for r in ('qwen','para','gpt','gemini')}}
            save(b/'config.json',config)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(b/'audio.wav')}):
                run(b/'bank.json',b/'config.json',b/'run',None,False)
            with patch('speech_bench.judging.call',side_effect=AssertionError('unready gold must not call models')):
                result=judge_run(b/'bank.json',b/'run',b/'config.json',b/'judge')
            self.assertEqual(result['modules']['读法']['coverage'],0)
            self.assertEqual(load(b/'judge/transcription_summary.json')['counts']['unknown'],2)

    def test_http_adapters_send_audio_and_blind_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'audio.wav';wav(p)
            with patch('speech_bench.transcription_adapters.post',return_value={'choices':[{'message':{'content':'{"transcript":"yin2 hang2"}'}}]}) as mock:
                row=transcribe({'provider':'gpt','model':'mock','base_url':'https://example.test'}, {'audio_path':str(p),'mode':'pinyin'})
            self.assertEqual(row['transcript'],'yin2 hang2')
            body=mock.call_args.args[1]
            self.assertEqual(body['messages'][0]['content'][1]['type'],'input_audio')
            self.assertNotIn('allowed',str(body))
            with self.assertRaises(ValueError):decode_text('{"verdict":"pass"}')

    def test_gpt_relisten_is_blind_and_uses_distinct_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'audio.wav';wav(p)
            settings={'provider':'gpt','model':'gpt-audio-1.5','base_url':'https://example.test'}
            request={'audio_path':str(p),'mode':'pinyin'}
            with patch('speech_bench.transcription_adapters.post',return_value={'choices':[{'message':{'content':'{"transcript":"yin2 hang2"}'}}]}) as mock:
                transcribe(settings,request)
                transcribe({**settings,'purpose':'independent_transcription'},request)
                transcribe({**settings,'purpose':'arbitration'},request)
            prompts=[c.args[1]['messages'][0]['content'][0]['text'] for c in mock.call_args_list]
            self.assertEqual(len(set(prompts)),3)
            for c in mock.call_args_list:
                self.assertEqual(c.args[1]['model'],'gpt-audio-1.5')
                self.assertNotIn('gold',str(c.args[1]))

    def test_same_gpt_model_uses_two_calls_and_separate_role_caches(self):
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);save(b/'bank.json',[self.bank['R061']]);wav(b/'audio.wav')
            config={'model_id':'mock','commands':{'reading':['model']},'transcription_cache':str(b/'cache'),
                    'transcribers':{r:{'model':'gpt-audio-1.5' if r!='para' else 'paraformer-zh','command':[r]}
                                    for r in ('primary','gpt','para','arbitrator')}}
            save(b/'config.json',config)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(b/'audio.wav')}):
                run(b/'bank.json',b/'config.json',b/'run',None,False)
            def adapter(command,payload,timeout):
                self.assertIn(command[0],('primary','gpt'))
                self.assertEqual(set(payload['items'][0]),{'id','audio_path','mode'})
                return {'results':[{'id':'R061','status':'ok','transcript':'zhe4 jia1 yin2 hang2 jin1 tian1 zheng4 chang2 ying2 ye4','test_role':command[0]}]}
            with patch('speech_bench.judging.call',side_effect=adapter) as mock:
                report=judge_run(b/'bank.json',b/'run',b/'config.json',b/'judge')
            self.assertEqual(mock.call_count,2)
            self.assertEqual(report['modules']['读法']['accuracy'],1)
            summary=load(b/'judge/transcription_summary.json')
            self.assertEqual(summary['transcription_routes']['pinyin']['configured_distinct_model_ids'],1)
            self.assertTrue(summary['transcription_routes']['pinyin']['same_model_repeated'])
            self.assertEqual(summary['transcription_routes']['spoken']['configured_distinct_model_ids'],2)
            self.assertEqual(len(list((b/'cache').glob('*.json'))),2)
            self.assertEqual(load(b/'judge/primary_transcripts.json')['R061']['test_role'],'primary')
            self.assertEqual(load(b/'judge/gpt_transcripts.json')['R061']['test_role'],'gpt')
            with patch('speech_bench.judging.call',side_effect=AssertionError('reuse matching cached transcriptions')):
                judge_run(b/'bank.json',b/'run',b/'config.json',b/'cached')

    def test_dual_end_to_end_cache_arbitration_and_offline_score(self):
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);item=self.bank['R001'];save(b/'bank.json',[item]);wav(b/'audio.wav')
            config={'model_id':'mock','commands':{'reading':['model']},'transcription_cache':str(b/'cache'),
                    'transcribers':{r:{'model':('gpt' if r=='arbitrator' else r),'command':[r]} for r in ('qwen','para','gpt','arbitrator')}}
            save(b/'config.json',config)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(b/'audio.wav')}):
                run(b/'bank.json',b/'config.json',b/'run',None,False)
            def adapter(command,payload,timeout):
                for req in payload['items']:self.assertEqual(set(req),{'id','audio_path','mode'})
                text='本次共有一千零八人报名。' if command==['para'] else '本次共有一万零八人报名。'
                return {'results':[{'id':r['id'],'status':'ok','transcript':text} for r in payload['items']]}
            with patch('speech_bench.judging.call',side_effect=adapter) as mock:
                result=judge_run(b/'bank.json',b/'run',b/'config.json',b/'judge')
                self.assertEqual(mock.call_count,3) # Qwen + Paraformer + disagreement-only GPT relisten.
            self.assertEqual(result['modules']['读法']['accuracy'],1)
            self.assertEqual(load(b/'judge/transcription_summary.json')['arbitration_calls'],1)
            self.assertTrue(load(b/'judge/transcription_summary.json')['arbitrator_matches_primary_model'])
            with patch('speech_bench.judging.call',side_effect=AssertionError('no new model calls')):
                again=judge_run(b/'bank.json',b/'run',b/'config.json',b/'cached')
                offline=score_run(b/'bank.json',b/'run',b/'offline',b/'judge/judgments.json')
            self.assertEqual(result,again);self.assertEqual(result,offline)

    def test_agreement_does_not_call_arbitrator(self):
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);save(b/'bank.json',[self.bank['R061']]);wav(b/'audio.wav')
            c={'model_id':'mock','commands':{'reading':['model']},'transcribers':{r:{'model':r,'command':[r]} for r in ('qwen','para','gpt','gemini')}}
            save(b/'config.json',c)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(b/'audio.wav')}):run(b/'bank.json',b/'config.json',b/'run',None,False)
            def adapter(command,payload,timeout):
                self.assertIn(command[0],('qwen','gpt'))
                return {'results':[{'id':'R061','status':'ok','transcript':'zhe4 jia1 yin2 hang2 jin1 tian1 zheng4 chang2 ying2 ye4'}]}
            with patch('speech_bench.judging.call',side_effect=adapter) as mock:
                judge_run(b/'bank.json',b/'run',b/'config.json',b/'judge')
                self.assertEqual(mock.call_count,2)

    def test_duplicate_batch_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);wav(b/'a.wav')
            c={'transcribers':{'qwen':{'model':'x','command':['mock']}}}
            with patch('speech_bench.judging.call',return_value={'results':[{'id':'wrong','status':'ok','transcript':'x'}]}):
                result=collect('qwen',[{'id':'R001','audio_path':str(b/'a.wav'),'mode':'spoken'}],c,b)
            self.assertEqual(result['R001']['status'],'failed')
