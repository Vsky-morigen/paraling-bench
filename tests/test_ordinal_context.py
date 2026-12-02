import unittest
from speech_bench.transcription import locate

class OrdinalTests(unittest.TestCase):
    def test_left_right_and_wrong_target(self):
        for raw,spoken,target,expected in [
            ('第1版规划预计2024年增长','第一版规划预计二零二四年增长','2024年','二零二四年'),
            ('围绕88VIP推出第2批新活动','围绕八八vip推出第二批新活动','88VIP','八八vip'),
            ('第1轮调研显示70后用户','第一轮调研显示八零后用户','70后','八零后')]:
            self.assertEqual(locate({'text':raw},target,spoken,'spoken'),(expected,''))
    def test_ambiguity_and_wrong_context(self):
        item={'text':'第1轮调研显示70后用户'}
        for text in ['第一轮调研显示七零后用户第一轮调研显示八零后用户',
                     '第二轮调研显示七零后用户',
                     '第1轮调研显示七零后用户第一轮调研显示八零后用户']:
            self.assertEqual(locate(item,'70后',text,'spoken')[1],'alignment_failed')
    def test_no_target_normalization(self):
        self.assertEqual(locate({'text':'版本第1批已发布'},'第1批','版本第一批已发布','spoken')[0],'第一批')
