import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from speech_bench.data import load,save,file_hash,digest
from speech_bench.runner import run
from speech_bench.retry_reading import retry_reading
from test_main_language import DATA,wav


class ReadingRetryTests(unittest.TestCase):
    def test_revision_replaces_successful_changed_text_and_updates_gold_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);original=load(DATA)[:3];save(root/'old.json',original)
            save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            wav(root/'old.wav');wav(root/'new.wav')
            data=bytearray((root/'new.wav').read_bytes());data[-2:]=b'\x01\x02';(root/'new.wav').write_bytes(data)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'old.wav')}):
                run(root/'old.json',root/'config.json',root/'run',None,False)
            unchanged=(root/'run/R001/output.wav').read_bytes()
            revised=load(root/'old.json');revised[1]['text']='这次仓库里有2050个纸箱。';revised[0]['gold']='一万零八 / 一万零八人'
            save(root/'new.json',revised)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'new.wav')}) as mock:
                result=retry_reading(root/'new.json',root/'config.json',root/'run','R002',root/'old.json')
            self.assertEqual(mock.call_count,1)
            self.assertEqual(result['successful_ids'],['R002'])
            self.assertEqual(load(root/'run/R002/model_input.json')['text'],revised[1]['text'])
            self.assertEqual(load(root/'run/manifest.json')['dataset_hash'],digest(revised))
            self.assertEqual(load(Path(result['attempt'])/'previous/manifest.json')['dataset_hash'],digest(original))
            self.assertEqual((root/'run/R001/output.wav').read_bytes(),unchanged)
            self.assertEqual((root/'run/R002/output.wav').read_bytes(),(root/'new.wav').read_bytes())
            self.assertEqual((Path(result['attempt'])/'previous/R002/output.wav').read_bytes(),(root/'old.wav').read_bytes())
            self.assertNotEqual(load(root/'run/reviews.template.json')['R001']['binding'],load(Path(result['attempt'])/'previous/reviews.template.json')['R001']['binding'])
            with patch('speech_bench.runner.call',side_effect=AssertionError('must not regenerate unchanged inputs')):
                again=retry_reading(root/'new.json',root/'config.json',root/'run','R002',root/'old.json')
            self.assertEqual(again['retried'],0)

    def test_failed_revision_marks_old_audio_unscorable_and_can_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'old.json',load(DATA)[:2]);wav(root/'audio.wav')
            save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'audio.wav')}):
                run(root/'old.json',root/'config.json',root/'run',None,False)
            new=load(root/'old.json');new[1]['text']='仓库里共有2050个纸箱。';save(root/'new.json',new)
            with patch('speech_bench.runner.call',return_value={'status':'call_failed','reason':'URLError'}):
                result=retry_reading(root/'new.json',root/'config.json',root/'run','R002',root/'old.json')
            self.assertEqual(result['remaining_failed_ids'],['R002'])
            self.assertEqual(load(root/'run/R002/prediction.json')['status'],'call_failed')
            self.assertNotIn('audio_path',load(root/'run/R002/prediction.json'))
            self.assertEqual(load(root/'run/manifest.json')['dataset_hash'],digest(new))
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'audio.wav')}):
                recovered=retry_reading(root/'new.json',root/'config.json',root/'run','R002',root/'old.json')
            self.assertEqual(recovered['remaining_failed_ids'],[])

    def test_revision_rejects_omitted_changed_input_before_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'old.json',load(DATA)[:2]);wav(root/'audio.wav')
            save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(root/'audio.wav')}):
                run(root/'old.json',root/'config.json',root/'run',None,False)
            new=load(root/'old.json');new[1]['text']='仓库里共有2050个纸箱。';save(root/'new.json',new)
            with patch('speech_bench.runner.call',side_effect=AssertionError('no API calls')):
                with self.assertRaisesRegex(ValueError,'every changed'):
                    retry_reading(root/'new.json',root/'config.json',root/'run','R001',root/'old.json')

    def test_retry_merges_only_failed_and_preserves_originals(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'bank.json',load(DATA)[:3]);wav(root/'fixture.wav')
            save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            def original(command,payload,timeout):
                return {'status':'ok','audio_path':str(root/'fixture.wav')} if payload['id']=='R001' else {'status':'call_failed','reason':'URLError'}
            with patch('speech_bench.runner.call',side_effect=original):
                run(root/'bank.json',root/'config.json',root/'run',None,False)
            previous_hash=file_hash(root/'run/R001/output.wav')
            previous_record=(root/'run/R001/prediction.json').read_bytes()
            def generate(command,payload,timeout):
                self.assertIn(payload['id'],('R002','R003'))
                return {'status':'ok','audio_path':str(root/'fixture.wav')} if payload['id']=='R002' else {'status':'call_failed','reason':'URLError'}
            with patch('speech_bench.runner.call',side_effect=generate) as mock:
                result=retry_reading(root/'bank.json',root/'config.json',root/'run','R001,R002,R003')
            self.assertEqual(mock.call_count,2)
            self.assertEqual(result['successful_ids'],['R002'])
            self.assertEqual(result['remaining_failed_ids'],['R003'])
            self.assertEqual(file_hash(root/'run/R001/output.wav'),previous_hash)
            self.assertEqual((root/'run/R001/prediction.json').read_bytes(),previous_record)
            self.assertTrue((root/'run/R002/output.wav').is_file())
            self.assertEqual(load(Path(result['attempt'])/'previous/R002/prediction.json')['status'],'call_failed')
            self.assertEqual(load(root/'run/summary.json')['modules']['读法']['status_counts'],{'pending_review':2,'call_failed':1})
            with patch('speech_bench.runner.call',side_effect=AssertionError('must skip successes')):
                self.assertEqual(retry_reading(root/'bank.json',root/'config.json',root/'run','R001,R002')['retried'],0)

    def test_changed_config_rejected_before_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'bank.json',load(DATA)[:1]);save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            with patch('speech_bench.runner.call',return_value={'status':'call_failed','reason':'mock'}):
                run(root/'bank.json',root/'config.json',root/'run',None,False)
            save(root/'config.json',{'model_id':'other','commands':{'reading':['mock']}})
            with patch('speech_bench.runner.call',side_effect=AssertionError('no calls')):
                with self.assertRaisesRegex(ValueError,'configuration'):
                    retry_reading(root/'bank.json',root/'config.json',root/'run','R001')
