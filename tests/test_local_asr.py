import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from speech_bench.data import load,save
from speech_bench.runner import run
from speech_bench.judging import judge_run
from speech_bench.transcription_adapters import transcribe
from test_main_language import DATA,wav


class LocalASRTests(unittest.TestCase):
    def test_sensevoice_disables_itn_and_strips_tags_only(self):
        model=Mock();model.generate.return_value=[{'text':'<|zh|><|NEUTRAL|><|Speech|><|woitn|>编号一二零'}]
        response=transcribe({'provider':'sensevoice'},{'audio_path':'unused.wav'},model)
        self.assertEqual(response['transcript'],'编号一二零')
        self.assertFalse(model.generate.call_args.kwargs['use_itn'])
        self.assertIn('<|zh|>',response['raw'][0]['text'])

    def test_local_profile_never_calls_gpt_even_on_conflict(self):
        bank={i['id']:i for i in load(DATA)}
        with tempfile.TemporaryDirectory() as temp:
            b=Path(temp);save(b/'bank.json',[bank['R001'],bank['R061']]);wav(b/'audio.wav')
            c={'model_id':'mock','commands':{'reading':['model']},'spoken_primary':'sense',
               'spoken_arbitration':False,'enabled_reading_modes':['spoken'],
               'transcribers':{r:{'model':r,'command':[r]} for r in ('primary','gpt','para','sense','arbitrator')}}
            save(b/'config.json',c)
            with patch('speech_bench.runner.call',return_value={'status':'ok','audio_path':str(b/'audio.wav')}):
                run(b/'bank.json',b/'config.json',b/'run',None,False)
            def adapter(command,payload,timeout):
                self.assertIn(command[0],('sense','para'))
                self.assertEqual([r['id'] for r in payload['items']],['R001'])
                text='本次共有一万零八人报名' if command[0]=='sense' else '本次共有一千零八人报名'
                return {'results':[{'id':'R001','status':'ok','transcript':text}]}
            with patch('speech_bench.judging.call',side_effect=adapter) as mocked:
                judge_run(b/'bank.json',b/'run',b/'config.json',b/'judged')
            self.assertEqual(mocked.call_count,2)
            summary=load(b/'judged/transcription_summary.json')
            self.assertEqual(summary['arbitration_calls'],0)
            self.assertFalse(summary['spoken_arbitration_enabled'])
            self.assertEqual(summary['counts']['conflict_targets'],1)
            self.assertEqual(load(b/'judged/target_evidence.json')['R001']['10008']['verdict'],'unknown')
            self.assertEqual(load(b/'judged/target_evidence.json')['R061']['银行']['reason'],'mode_disabled')
