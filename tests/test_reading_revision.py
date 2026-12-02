import unittest
from pathlib import Path
from speech_bench.data import read_bank,targets
from speech_bench.transcription import compare

ROOT=Path(__file__).resolve().parents[1]


class ReadingRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.current={r['id']:r for r in read_bank(ROOT/'data/main_language/questions.json')}
        cls.previous={r['id']:r for r in read_bank(ROOT/'data/main_language/questions.before-reading-v1.1.json')}

    def test_clock_minute_unit_can_be_omitted_but_not_digits(self):
        for sid,accepted,rejected in [
            ('R023',['十四点十五分','十四点十五','下午两点十五分','下午两点十五'],['十四点','十四点五十']),
            ('R024',['九点零五分','九点零五'],['九点五十','九点'])]:
            item=self.current[sid]
            for reading in accepted+rejected:
                transcript=item['text'].replace(item['target'],reading)
                result=compare(item,item['target'],{'status':'ok','transcript':transcript})
                self.assertEqual(result['verdict'],'pass' if reading in accepted else 'fail',reading)
        self.assertEqual(self.current['R025'],self.previous['R025'])

    def test_math_is_embedded_without_changing_target(self):
        for sid in ('R047','R048','R049','R050','R051'):
            item=self.current[sid];old=self.previous[sid]
            self.assertNotIn('请读',item['text'])
            self.assertNotEqual(item['text'],old['text'])
            self.assertEqual(targets(item),targets(old))
            self.assertEqual(item['target'],old['target'])
            self.assertTrue(item['text'].split(item['target'])[0])
            self.assertTrue(item['text'].split(item['target'])[1].strip('，。'))
            allowed=next(iter(targets(item).values()))
            reading=allowed[0] if isinstance(allowed,list) else allowed
            transcript=item['text'].replace(item['target'],reading)
            self.assertEqual(compare(item,item['target'],{'status':'ok','transcript':transcript})['verdict'],'pass')

    def test_no_other_samples_changed(self):
        changed={'R023','R024','R047','R048','R049','R050','R051'}
        self.assertEqual(set(self.current),set(self.previous))
        self.assertEqual(len(self.current),227)
        for sid,item in self.current.items():
            if sid not in changed:self.assertEqual(item,self.previous[sid],sid)
