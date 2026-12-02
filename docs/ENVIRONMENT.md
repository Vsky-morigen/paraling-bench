# 环境与裁判配置：2026-11-21

继续使用桌面 `bench/code/.venv`，无需重建环境。

| 项目 | 当前状态 |
| --- | --- |
| Python | 3.12.4，原有虚拟环境 |
| PyTorch / torchaudio | 原有 2.15.0+cpu / 2.11.1+cpu，保留版本 |
| Transformers | 原有 4.57.6，保留版本 |
| FunASR / ModelScope | 已补装 1.4.27 / 1.40.3 及所需依赖 |
| Paraformer-zh 权重 | 已下载至 `D:/bench_models/paraformer-zh`，约 0.9GB |
| Paraformer 验证 | 已通过实际批处理适配器转写官方中文样例；含模型初始化约 28 秒，不代表准确率校准 |
| GPT 音频模型 | 主语言复听及副语言表达的原 Gemini 路径，默认改为 `gpt-audio-1.5` |
| OpenAI 密钥 | 当前运行进程未检测到，需在运行终端设置；未调用付费接口 |
| 原 Qwen7B 路径 | 已改为 GPT，当前不需要部署 Qwen |

安装前后依赖清单及模型文件 SHA256 已保存至本次交付目录 `outputs/main_language_env_20261120`。为满足 Hydra 的依赖约束，OmegaConf 从 2.4.0 调整为 2.3.1；主要模型和音频库版本保留。`pip check` 已通过。FFmpeg 未加入 PATH，但本次 WAV 转写已正常运行，无需为该流程额外安装。

2026-11-24 已接入本地双ASR：SenseVoiceSmall权重位于 D:/bench_models/SenseVoiceSmall，零API本地配置和实测说明见 [docs/LOCAL_ASR.md](../docs/LOCAL_ASR.md)。

## 现在怎么启动

在 `C:/Users/Vsky/Desktop/bench/code` 的 PowerShell 中执行：

```powershell
.\.venv\Scripts\Activate.ps1
$env:OPENAI_API_KEY="你的 OpenAI API 密钥"
python -m speech_bench.cli main-language validate --dataset data/main_language/questions.json
```

若终端不允许激活，可直接用 `.\.venv\Scripts\python.exe` 替代 `python`，子进程会沿用同一个解释器。不需要设置 Gemini 密钥。

当前转写与复听拼音仍需 OpenAI 密钥，字符串只用本地 Paraformer 与 SenseVoiceSmall，不再需要 Qwen 地址。已有读法音频可直接运行 `judge`，不会重新生成。新接入被测模型时再填写生成适配命令，见 [docs/MAIN_LANGUAGE.md](../docs/MAIN_LANGUAGE.md)。

## D 盘与显存

2026-11-20 核验：D盘约有119GB空闲，显卡为 RTX 3050 Laptop 4GB，物理内存约16GB，当时可用约2.3GB，PyTorch 为 CPU 版。当前用 GPT 替换 Qwen，不以本机部署7B为前置条件，不需要更换 PyTorch 或下载新大模型。旧 Qwen 配置仍可显式使用，CPU/磁盘卸载和量化未验证。

## 临时 GPT 方案的含义

拼音为 GPT A＋GPT B，同模型分开调用、不同提示词、分别缓存；口语字符串为 Paraformer＋SenseVoiceSmall。冲突时通过 `arbitrator` 调用 GPT，盲复听，不提供前两路结果或金标。拼音组不构成两个独立模型，复听也不是新增独立模型。结果记录实际模型和同模型重复标志。副语言表达配置不在本轮修改范围。新配置使用新评分目录，已有音频和历史结果不覆盖；评分公式、题库不变。

选择依据：[OpenAI 音频模型文档](https://developers.openai.com/api/docs/models/gpt-audio-1.5)明确支持音频输入与 Chat Completions；[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)说明本地部署方法和内存要求。Paraformer 使用[官方仓库](https://www.modelscope.cn/models/iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch)，只下载 PyTorch 推理必需文件，未重复下载 ONNX 权重。
