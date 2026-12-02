import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from speech_bench.data import load,save,model_input,file_hash
from speech_bench.gpt_tasks import answer_audio,reuse_reading
from speech_bench.prepare_input_audio import prepare_audio
from speech_bench.runner import run,score_run
from test_main_language import DATA,wav


class GPTAllTasksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.bank={i['id']:i for i in load(DATA)}

    def test_audio_input_allowlist_and_strict_output(self):
        with tempfile.TemporaryDirectory() as temp:
            audio=Path(temp)/'question.wav';wav(audio)
            for sid in ('T001','Q001'):
                item=self.bank[sid];request=model_input(item,audio,{})
                request.update(text='SECRET QUESTION TRANSCRIPT',gold='SECRET GOLD')
                text=json.dumps(item['gold']) if sid=='T001' else 'a\n'
                raw={'choices':[{'message':{'content':text}}]}
                with patch('speech_bench.gpt_tasks.post',return_value=raw) as mock:
                    result=answer_audio(request,'gpt-audio-1.5','https://example.test/v1',180)
                body=mock.call_args.args[1]
                self.assertNotIn('SECRET QUESTION',str(body));self.assertNotIn('SECRET GOLD',str(body))
                self.assertEqual(body['messages'][0]['content'][1]['type'],'input_audio')
                content=json.loads(body['messages'][0]['content'][0]['text'])
                if sid=='T001':
                    self.assertEqual(content['tools'],item['tools'])
                    self.assertEqual(result['calls'],item['gold'])
                else:
                    self.assertEqual(content['options'],dict(zip('ABCD',item['options'])))
                    self.assertEqual(result['answer'],'a\n')
            with patch('speech_bench.gpt_tasks.post',return_value={'choices':[{'message':{'content':'```json\n[]\n```'}}]}):
                result=answer_audio(model_input(self.bank['T001'],audio,{}),'gpt-audio-1.5','https://example.test',180)
            self.assertIsNone(result['calls'])
            self.assertEqual(result['parse_error'],'tool_output_not_json_array')
            with patch('speech_bench.gpt_tasks.post',return_value={'choices':[{'message':{'content':'[{"seconds": NaN}]'}}]}):
                invalid=answer_audio(model_input(self.bank['T001'],audio,{}),'gpt-audio-1.5','https://example.test',180)
            self.assertIsNone(invalid['calls'])

    def test_question_synthesis_resume_retries_failures_without_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'bank.json',[self.bank[i] for i in ('R001','T001','Q001')]);wav(root/'sample.wav')
            def generate(payload,*args):
                self.assertEqual(set(payload),{'id','task','text','instruction','context'})
                self.assertEqual(payload['context'],'')
                self.assertEqual(payload['text'],self.bank[payload['id']]['text'])
                if payload['id']=='Q001':raise OSError('mock transport failure')
                return {'status':'ok','audio_path':str(root/'sample.wav')}
            with patch('speech_bench.prepare_input_audio.generate',side_effect=generate) as mock:
                report=prepare_audio(root/'bank.json',root/'inputs')
            self.assertEqual(mock.call_count,2);self.assertEqual(report['remaining_ids'],['Q001'])
            original=file_hash(root/'inputs/T001.wav')
            with patch('speech_bench.prepare_input_audio.generate',return_value={'status':'ok','audio_path':str(root/'sample.wav')}) as mock:
                again=prepare_audio(root/'bank.json',root/'inputs',resume=True)
            self.assertEqual(mock.call_count,1);self.assertTrue(again['complete'])
            self.assertEqual(file_hash(root/'inputs/T001.wav'),original)
            self.assertFalse((root/'inputs/R001.wav').exists())
            self.assertEqual(len(list((root/'inputs/attempts').glob('*.json'))),3)
            with patch('speech_bench.prepare_input_audio.generate',side_effect=AssertionError('must reject mismatched voice')):
                with self.assertRaisesRegex(ValueError,'mismatch'):
                    prepare_audio(root/'bank.json',root/'inputs',voice='echo',resume=True)

    def test_all_modules_reuse_reading_then_score_tools_and_qa_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);items=[self.bank[i] for i in ('R001','T001','Q001')]
            save(root/'bank.json',items);save(root/'reading.json',[items[0]])
            wav(root/'sample.wav');(root/'inputs').mkdir()
            for sid in ('T001','Q001'):wav(root/'inputs'/(sid+'.wav'))
            config={'model_id':'gpt-audio-1.5','commands':{r:['mock'] for r in ('reading','tools','qa')},'input_audio_dir':str(root/'inputs')}
            save(root/'config.json',config)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'sample.wav')}):
                run(root/'reading.json',root/'config.json',root/'old',None,False)
            original=file_hash(root/'old/R001/output.wav')
            def post(url,body,key,timeout):
                fields=json.loads(body['messages'][0]['content'][0]['text'])
                text=json.dumps(self.bank['T001']['gold']) if 'tools' in fields else self.bank['Q001']['gold']
                return {'choices':[{'message':{'content':text}}]}
            def adapter(command,payload,timeout):
                if payload['task']=='reading':return reuse_reading(payload,root/'old','gpt-audio-1.5')
                return answer_audio(payload,'gpt-audio-1.5','https://example.test',timeout)
            with patch('speech_bench.runner.call',side_effect=adapter),patch('speech_bench.gpt_tasks.post',side_effect=post) as mock:
                run(root/'bank.json',root/'config.json',root/'full',None,False)
                report=score_run(root/'bank.json',root/'full',root/'scores',None)
            self.assertEqual(mock.call_count,2)
            self.assertEqual(set(report['modules']),{'读法','工具任务','知识问答'})
            self.assertEqual(report['modules']['工具任务']['accuracy'],1)
            self.assertEqual(report['modules']['知识问答']['accuracy'],1)
            self.assertEqual(report['modules']['读法']['status_counts'],{'pending_review':1})
            self.assertIsNone(report['combined_score'])
            self.assertEqual(file_hash(root/'old/R001/output.wav'),original)
            self.assertIn('imported_from_run',load(root/'full/R001/response.json'))
            changed=model_input(items[0],None,{});changed['text']='different text'
            with self.assertRaisesRegex(ValueError,'differs'):
                reuse_reading(changed,root/'old','gpt-audio-1.5')
