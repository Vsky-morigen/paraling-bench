import base64
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from speech_bench.gpt_generation import generate, safe_failure, normalize_streaming_wav, repair_file
from paraling_bench.audio import validate_audio,InvalidAudio
from speech_bench.runner import run
from speech_bench.data import load, save
from test_main_language import wav, DATA


class GPTGenerationTests(unittest.TestCase):
    def test_stream_header_repair_preserves_samples_and_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'original.wav';wav(p)
            original=p.read_bytes();streamed=bytearray(original)
            struct.pack_into('<I',streamed,4,0xffffffff);struct.pack_into('<I',streamed,40,0xffffffff)
            p.write_bytes(streamed)
            with self.assertRaises(InvalidAudio):validate_audio(p)
            normalized,changed=normalize_streaming_wav(bytes(streamed))
            self.assertTrue(changed);self.assertEqual(normalized,original)
            result=repair_file(p,root/'repaired')
            self.assertEqual(p.read_bytes(),bytes(streamed))
            self.assertEqual(Path(result['audio_path']).read_bytes(),original)
            self.assertEqual(repair_file(p,root/'repaired'),result)
            broken=bytearray(streamed);broken.pop()
            with self.assertRaises(InvalidAudio):normalize_streaming_wav(bytes(broken))
            corrupt=bytearray(original);struct.pack_into('<I',corrupt,4,0xffffffff)
            self.assertFalse(normalize_streaming_wav(bytes(corrupt))[1])

    def test_generation_normalizes_actual_stream_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);wav(root/'fixture.wav');audio=bytearray((root/'fixture.wav').read_bytes())
            struct.pack_into('<I',audio,4,0xffffffff);struct.pack_into('<I',audio,40,0xffffffff)
            raw={'choices':[{'message':{'audio':{'data':base64.b64encode(audio).decode()}}}]}
            with patch('speech_bench.gpt_generation.post',return_value=raw):
                result=generate({'task':'reading','text':'测试'},'gpt-audio-1.5','alloy',root/'generated')
            self.assertTrue(result['audio_header_normalized'])
            self.assertEqual(Path(result['audio_path']).read_bytes()[44:],bytes(audio)[44:])
            self.assertEqual(Path(result['original_audio_path']).read_bytes(),bytes(audio))

    def test_safe_http_error_preserves_code_without_credentials(self):
        key='sk-test-secret'
        error=HTTPError('https://example.test',401,'unauthorized',{},io.BytesIO(json.dumps({'error':{
            'code':'invalid_api_key','type':'invalid_request_error','message':key,'param':key}}).encode()))
        with patch.dict('os.environ',{'OPENAI_API_KEY':key}):
            result=safe_failure(error)
        self.assertEqual(result['api_code'],'invalid_api_key')
        self.assertEqual(result['http_status'],401)
        self.assertNotIn(key,str(result))

    def test_missing_key_is_reported_and_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);save(root/'bank.json',[load(DATA)[0]])
            save(root/'config.json',{'model_id':'mock','commands':{'reading':['mock']}})
            with patch.dict('os.environ',{},clear=True):
                failure=safe_failure(ValueError('missing key'))
            self.assertEqual(failure['reason'],'missing_api_key')
            with patch('speech_bench.runner.call',return_value=failure):
                run(root/'bank.json',root/'config.json',root/'run',None,False)
            result=load(root/'run/R001/prediction.json')
            self.assertEqual(result['reason'],'missing_api_key')
            self.assertEqual(result['status'],'call_failed')

    def test_audio_request_no_gold_and_saved_wav(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); sample=root/'sample.wav';wav(sample)
            response={'id':'response-mock','model':'gpt-audio-1.5','choices':[{'message':{'audio':{
                'data':base64.b64encode(sample.read_bytes()).decode(),'transcript':'mock'}}}]}
            with patch('speech_bench.gpt_generation.post',return_value=response) as mock:
                result=generate({'task':'reading','text':'这家银行今天正常营业。','gold':'secret-gold'},
                    'gpt-audio-1.5','alloy',root/'generated')
            body=mock.call_args.args[1]
            self.assertNotIn('secret-gold',str(body))
            self.assertEqual(body['audio'],{'voice':'alloy','format':'wav'})
            self.assertEqual(Path(result['audio_path']).read_bytes(),sample.read_bytes())
            with patch('speech_bench.gpt_generation.post',return_value={'choices':[{'message':{}}]}):
                with self.assertRaises(ValueError):
                    generate({'task':'reading','text':'测试'},'gpt-audio-1.5','alloy',root)

    def test_runner_persists_generated_audio_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);wav(root/'fixture.wav');save(root/'bank.json',[load(DATA)[0]])
            save(root/'config.json',{'model_id':'gpt-audio-1.5','commands':{'reading':['python','-m','speech_bench.gpt_generation']}})
            raw={'choices':[{'message':{'audio':{'data':base64.b64encode((root/'fixture.wav').read_bytes()).decode()}}}]}
            def call(command,payload,timeout):
                return generate(payload,'gpt-audio-1.5','alloy',root/'generated')
            with patch('speech_bench.runner.call',side_effect=call), patch('speech_bench.gpt_generation.post',return_value=raw) as mock:
                run(root/'bank.json',root/'config.json',root/'run',None,False)
                run(root/'bank.json',root/'config.json',root/'run',None,True)
            self.assertEqual(mock.call_count,1)
            self.assertTrue((root/'run/R001/output.wav').is_file())
