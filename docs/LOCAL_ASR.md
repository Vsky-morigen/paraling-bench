# 本地双ASR：2026-11-24

字符串读法默认改为 **SenseVoiceSmall＋Paraformer-zh**，在已有 `.venv` 的 CPU 环境运行。SenseVoice 使用 `language=zh, use_itn=False`，仅去除语种、情绪等控制标签，保存原始返回；不把识别文字转换成正确答案。每一路批处理只初始化一次模型，不需新服务或GPU环境。

已实际验证现有64题：两路各64/64返回有效转写，耗时约350秒，API调用为0；当前未修改定位器和金标，程序判定22通过、13失败、29未知，不作为已校准准确率。完整权重SHA256、软件版本及验证摘要保存在 `LOCAL_ASR_artifacts.json`。逐题转写和提取依据已另存，不覆盖旧评分。

| 模型 | 权重位置 | 来源 |
| --- | --- | --- |
| SenseVoiceSmall | `D:/bench_models/SenseVoiceSmall` | https://modelscope.cn/models/iic/SenseVoiceSmall |
| Paraformer-zh | `D:/bench_models/paraformer-zh` | https://modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch |

SenseVoice 权重约936MB，许可证按官方模型许可核对，不能按 FunASR 工具许可推断。源文件及权重SHA256记录见本次交付的 `download_manifest.json`；Paraformer沿用先前已下载版本。固定权重、环境版本、配置、音频校验值与代码版本后离线运行，仍不宣称跨硬件逐位一致。

## 只运行本地字符串裁判

```cmd
.\.venv\Scripts\python.exe -m speech_bench.cli main-language judge --dataset data/main_language/questions.json --run runs/gpt_reading_all01 --config configs/main_language.local_asr.example.json --output runs/local_dual_asr01
```

此配置禁用拼音组，不需要 OpenAI 密钥，不重新生成音频，也不调用GPT仲裁。只转写具备当前评分条件的64题字符串音频；6题英文发音仍未就绪。原目录共98道题，结果中禁用的拼音题标 `mode_disabled`，所以全读法覆盖率不能当作64题子集的覆盖率。

主要文件：`sense_transcripts.json`、`para_transcripts.json` 保存两路转写；`target_evidence.json` 保存目标提取、原因、模型和结论；`transcription_summary.json` 保存模式范围、冲突数和API复听次数。`arbitration_triggered=true`表示转写有冲突，`arbitration_called=false`表示没有实际复听调用。字符串默认不调用付费复听，冲突保留 `unknown`。

## 正常全量配置

`configs/main_language.example.json` 和 `configs/main_language.gpt_all.example.json` 也已切换字符串公共路径：`spoken_primary=sense`、`spoken_arbitration=false`。拼音仍用原GPT双路及复听，工具/问答的被测模型推理也仍按原配置调用GPT。完整227题并非零API；纯本地验证必须使用上面的 `configs/main_language.local_asr.example.json`。

当前题库和比较算法不变，先前定位器问题、候选读法漏收及双路共错风险也没有因此消失。本轮只验证本地转写接入与运行，不宣称准确率已校准。不覆盖旧评分目录。更换模型后应另建结果目录，并复核正确、错读和边界样本。
