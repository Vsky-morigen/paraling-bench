# 主语言评测

2026-11-24 更新：字符串读法默认改为本地 SenseVoiceSmall＋Paraformer，冲突保留未知、不自动调用GPT。拼音暂用原GPT方案。纯本地验证命令、适用范围及权重位置见 [docs/LOCAL_ASR.md](../docs/LOCAL_ASR.md)。下文旧GPT字符串配置属于上一轮历史说明，以本段和当前JSON配置为准。

## 一条命令连续运行

在已设置 OpenAI 密钥的 CMD 中，从工程目录执行：

```cmd
run_main_language_all.cmd
```

启动文件自动准备工具/问答的129份输入音频，最多补试3轮，只重试尚未成功项；齐备后自动运行227题评测，并复用已有98份读法输出。每一步都检查退出状态，输入未齐或运行异常会停止，不打印虚假的成功结果路径。使用新的随机运行目录，不覆盖旧结果。保持终端、网络、代理运行并避免电脑休眠。全部任务执行完成后，仍需查看报告中的覆盖率、失败和未知项，不能把进程正常结束当作满覆盖率。

## 主语言全量评测：227题

当前 GPT 全量配置为 `configs/main_language.gpt_all.example.json`：读法98题复用 `runs/gpt_reading_all01` 已有输出（逐题核对模型、原输入及音频校验值），工具30题和问答99题听音频后重新作答。工具输出调用JSON，按工具名、参数和次数匹配，不实际操作设备；此版通过题目给出的工具JSON约束文本输出，不宣称测试原生工具API执行成功率。问答严格返回单个大写 A—D。三模块分别报告准确率和覆盖率，不合成总分。

第一步，在已配置密钥的 CMD 中生成129份问题输入音频；只朗读题干，不给合成模型答案、选项或标准调用：

```cmd
.\.venv\Scripts\python.exe -m speech_bench.prepare_input_audio --dataset data/main_language/questions.json --output data/main_language/input_audio --resume
```

完成时 `complete` 应为 true、`remaining_ids` 应为 []。若有失败，重复原命令会跳过成功文件、重试失败项；每次尝试单独记录。目录已有音频但无匹配清单时不会覆盖。可先加 `--ids "T001,Q001"` 小量检查，再省略 `--ids` 用同一命令继续。音频在 `input_audio/T001.wav`、`Q001.wav` 等位置；程序验证结构、非全静音及校验值，首次请抽查合成音频是否忠实题干。该步骤是题库音频制作，不是对被测模型打分。

第二步，全量运行并评分（同样会调用付费API）：

```cmd
.\.venv\Scripts\python.exe -m speech_bench.cli main-language evaluate --dataset data/main_language/questions.json --config configs/main_language.gpt_all.example.json --output runs/gpt_main_all01
```

输出目录必须是新的。原来的读法目录不改动，已生成的98题音频经验证后复制进本次预测目录，不重新生成；复用来源会保存到逐题响应。工具和问答只接收问题音频、允许的选项或工具定义及上下文，不接收题干转写、答案、来源和审核记录。全量结果在 `runs/gpt_main_all01/judging/scores/summary.json`，逐题预测在 `predictions`，读法转写和复听证据在 `judging`。相同音频和裁判配置的转写缓存继续复用。

也可把第二步拆开，先保存所有预测，再单独运行裁判或离线汇总：

```cmd
.\.venv\Scripts\python.exe -m speech_bench.cli main-language run --dataset data/main_language/questions.json --config configs/main_language.gpt_all.example.json --output runs/gpt_main_predictions01
.\.venv\Scripts\python.exe -m speech_bench.cli main-language judge --dataset data/main_language/questions.json --config configs/main_language.gpt_all.example.json --run runs/gpt_main_predictions01 --output runs/gpt_main_judged01
```

运行中断的 `run` 可用原命令加 `--resume`，但已有调用失败记录仍保留，不会静默重试。题干、配置或音频变化会拒绝续跑。读法9题的未就绪金标和工具提醒内容的语义等价复核仍按既有规则保留未知/待复核；它们参与覆盖率统计，不计为模型答错。副语言表达仍是独立入口；副语言理解尚未定义，不生成占位分数。

2026-11-21：按用户要求，原 Qwen 公共路径改为 `primary` 角色，使用 GPT。拼音 A/B 分开请求、使用不同通用提示词，不共享另一方结果或角色缓存；两者是同一模型，不是两个独立模型，不能把一致率当作可靠性保证。`transcription_summary.json` 的 `transcription_routes` 记录各组角色、实际模型标识及是否同模型重复；逐目标证据也记录模型。旧版显式 `qwen` 配置保持兼容。这批音频同样由 GPT 生成，正式报告需说明生成和裁判模型重用。

对当前已经生成完成的新版98题运行裁判，不重新生成音频：

```cmd
.\.venv\Scripts\python.exe -m speech_bench.cli main-language judge --dataset data/main_language/questions.json --run runs/gpt_reading_all01 --config configs/main_language.example.json --output runs/gpt_reading_judged_gpt01
```

在已设置 `OPENAI_API_KEY` 的同一个 CMD 中执行。此命令会产生转写与复听费用，结果目录必须是新的。音频抽查与裁判校准是不同步骤，首次应核对少量拼音、时间和符号题的实际转写及判定，保留已知错读校准样例。


## 题库修订 reading-v1.1（2026-11-21）

完整 Excel 为 `data/main_language/中文主语言初版题库_reading-v1.1_227条.xlsx`，含读法98题、工具30题、问答99题及本轮7题修改对照。来源、许可、全部工具定义、选项及允许读法均保留。

### 新题干在原目录重新生成并替换

在已设置 OpenAI 密钥的 CMD 中运行：

```cmd
.\.venv\Scripts\python.exe -m speech_bench.retry_reading --dataset data/main_language/questions.json --previous-dataset data/main_language/questions.before-reading-v1.1.json --config configs/main_language.gpt_reading.example.json --run runs/gpt_reading_all01 --ids "R047,R048,R049,R050,R051"
```

`--previous-dataset` 显式指定旧版本，允许替换题干已变的成功预测。程序核对配置及输入变化，只为这5题生成新音频；成功后替换原 `<题号>/output.wav`，其余93题不重生成。原文件和记录备份在 `retry_attempts/<本次编号>/previous`，本次生成有独立代码和模型记录。原目录清单更新到新题库版本，并更新两道时间题的允许答案绑定；不会沿用旧裁判结论。再次执行会跳过已经对应新题干的成功题。

若某题本次调用失败，旧音频暂保留，但预测标记失败，不能冒充新版有效结果；`remaining_failed_ids` 会列出，重新执行同一命令即可重试。替换后旧快照只能用于查看历史，不再直接用于当前目录评分；当前目录评分使用 `questions.json`。

当前 `data/main_language/questions.json` 已更新：R023、R024 的时:分读法允许省略末尾“分”，仍要求小时、分钟数值正确；带秒的 R025 不变。R047—R051 的公式表达改成自然句中的组成部分，考查目标和允许读法保留。完整对照见 `data/main_language/READING_CHANGES_v1.1.md`。

首次执行上述替换命令前，`runs/gpt_reading_all01` 对应旧题库 `data/main_language/questions.before-reading-v1.1.json`，直接按新版评分会被数据校验拒绝。执行替换后，当前目录转为新版记录，复用其余93题音频，R023、R024 按新答案重新评分。本次代码交付没有自行发起付费生成，需在用户已设置密钥的终端执行命令。评分公式与裁判算法不变；比较结果时注明题库版本。

## 先用 GPT 生成读法音频

### 补生成失败题，音频仍放原目录

```cmd
.\.venv\Scripts\python.exe -m speech_bench.retry_reading --dataset data/main_language/questions.before-reading-v1.1.json --config configs/main_language.gpt_reading.example.json --run runs/gpt_reading_all01 --ids "R011,R019,R020,R033,R039,R056,R062,R069,R073,R077,R079,R099"
```

仅重试指定题中仍失败或缺失的读法题，成功题自动跳过。数据和模型配置须与原运行一致；成功音频保存到原 `<题号>/output.wav`，更新原目录逐题预测及汇总。原失败记录、重试的独立代码和模型信息保存在 `retry_attempts`。若仍有失败，命令末尾列出 `remaining_failed_ids`，可再次运行重试。该命令会调用生成 API，不调用裁判；不要同时在同一运行目录启动多个生成或补生成进程。重试后的指标代表补生成版本，与首次单次调用结果不等价；首次失败记录和汇总均有备份。旧 `--resume` 仍不会重试已有失败。

GPT 返回的标准 44 字节 PCM16 WAV 若同时使用两个 `0xFFFFFFFF` 流式长度占位值，适配器会保留原始文件、另存只修正长度头的 WAV，再执行原有严格校验。波形数据不变；普通损坏或帧不完整的文件仍拒绝。旧文件可用 `python -m speech_bench.gpt_generation --repair-wav 原文件.wav --audio-dir generated_audio/gpt_reading/recovered` 本地修复，不调用 API。修复旧文件不会改写既有失败预测或自动推断题号；新生成运行自动使用修复后的音频。

生成失败会记录 `call_failed`，并在 `prediction.json` 与 `response.json` 保存安全的错误字段：`missing_api_key` 表示运行终端未设置密钥；HTTP 401 通常为认证问题，429 查看 `api_code` 区分额度与限流，400/404 查看 `api_code`、`api_param` 定位模型或参数问题。不会保存完整 API 错误正文或密钥。旧版只记录 `RuntimeError` 的失败无法还原，需要在原终端重新诊断；可在 CMD 用 `.\.venv\Scripts\python.exe -m speech_bench.gpt_generation < runs/gpt_reading_try01/R001/model_input.json` 重试单题并直接查看安全结果。该重试在密钥有效时可能产生费用。正式重新运行使用新输出目录，失败记录不会被 `--resume` 自动重试。

已提供 `configs/main_language.gpt_reading.example.json`，直接调用 `gpt-audio-1.5` 生成 WAV，音色 `alloy`；使用现有 `.venv`，不需额外 SDK。需设置 `OPENAI_API_KEY`，该操作会产生 API 费用。此配置只支持读法，不生成工具或问答的输入音频，不调用任何裁判。

```powershell
cd C:\Users\Vsky\Desktop\bench\code
$env:OPENAI_API_KEY="你的密钥"
.\.venv\Scripts\python.exe -m speech_bench.cli main-language run --dataset data/main_language/questions.json --config configs/main_language.gpt_reading.example.json --output runs/gpt_reading_smoke_001 --ids "R001,R061"
```

全部 98 道读法题：

```powershell
$ids = ((Get-Content data/main_language/questions.json -Raw -Encoding UTF8 | ConvertFrom-Json | Where-Object { $_.module -eq "读法" }).id) -join ','
$run = "runs/gpt_reading_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe -m speech_bench.cli main-language run --dataset data/main_language/questions.json --config configs/main_language.gpt_reading.example.json --output $run --ids $ids
```

正式音频保存在本次输出目录的 `<题号>/output.wav`，同时保存输入、响应元信息、预测及校验值。没有裁判时读法分数为空是正常现象。保留 `$run` 和 `$ids`，原命令加 `--resume` 可继续未保存结果的题，不重做已有结果（失败记录也保留）。`generated_audio/gpt_reading` 为适配器原始音频副本。此 GPT 模型同时出现在后续裁判配置中，作为正式对比实验时需注明模型重用。

流程：被测模型生成 WAV → 两个模型分别盲转写 → 程序定位目标并匹配允许答案 → 拼音转写冲突时 GPT 独立复听，字符串冲突保留未知 → 保存证据、自动汇总。转写模型只接收音频和通用转写要求，不获得题干、金标或其他模型的答案。日常运行不需要逐条人工听评。

| 读法类别 | 第一路 | 第二路 | 比较对象 |
| --- | --- | --- | --- |
| 多音字消歧、中文简称 | GPT A：gpt-audio-1.5 | GPT B：gpt-audio-1.5 | 实际带调拼音与允许拼音 |
| 数字、日期时间、单位、符号、字母及混合字符串 | 本地 Paraformer-zh | 本地 SenseVoiceSmall | 实际口语文字与允许展开读法 |
| 英文单词、连续英文短语 | 暂不自动评分 | 暂不自动评分 | 现有普通英文文字答案不能证明发音正确，需另补发音金标与验证方案 |

两路提取结果相同，或分别命中允许答案，直接判定；拼音组两路均有效但实际读法不同，调用 `gpt-audio-1.5`，用不同的复听提示词重新转写。复听与其中一路一致，或与其中一路分别命中允许答案，才确认结论；三次各异则未知。一路转写失败、听不清、无法定位，不作为有效冲突，保留未知；网络故障及 HTTP 429/5xx 自动额外重试一次。未知不计为模型答错，同时报告覆盖率。

**临时无 Gemini 方案：拼音第二路与仲裁都使用 GPT，属于同一模型的不同调用，不是第三个独立模型。**仲裁不接收前两路结果；缓存按角色区分，不能直接复用第二路的转写冒充复听。结果记录 `arbitrator_matches_primary_model`。更换仲裁模型须新建运行，不覆盖历史结果。

**当前题库有 3 道中文简称的答案仍是汉字，缺少拼音金标，另有 6 道英文发音题未就绪。**这些题保留生成音频，但跳过转写调用并明确列为未知。此版不修改题库、不猜测答案。拼音要求全句音节数与汉字数一致；口语文字用目标左右短语定位。对齐失败不做模糊猜测。Paraformer 如果恢复成原始数字、字母等书面字符串，会被标为 `non_verbatim`，不能凭恢复后的文字判断实际读法。正式跑分前需用少量已知正确和错误音频验证两路的辨音与逐字转写能力。

## 接入前准备

在本目录执行：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[funasr]"
$env:OPENAI_API_KEY="你的密钥"
```

编辑两个配置文件：

- `configs/main_language.example.json`：填写被测模型版本、三个任务的适配命令及输入音频目录。
- `configs/main_language.transcription.example.json`：`primary`、`gpt`、`arbitrator` 都使用 GPT，`para` 使用本地 Paraformer。若修改版本，两个配置文件的模型标识须同步。

当前不需要 Qwen 服务，不需要新增本地模型或 GPU 环境。Paraformer 在 CPU 本地运行，同批音频只初始化一次，`model_path` 指定已下载目录。设置 OpenAI 密钥即可调用 GPT。实际环境见 [docs/ENVIRONMENT.md](../docs/ENVIRONMENT.md)。

一键生成、裁判、评分：

```cmd
python -m speech_bench.cli main-language evaluate --dataset data/main_language/questions.json --config configs/main_language.example.json --output runs/main_auto --ids R001,R061
```

对已有预测只运行裁判（不会重新调用被测模型）：

```cmd
python -m speech_bench.cli main-language judge --dataset data/main_language/questions.json --run runs/main_first --config configs/main_language.example.json --output runs/main_judged
```

先用两题检查生成、拼音与 ASR 两条路径，再去掉 `--ids` 运行全部题。工具和问答还需准备问题音频，见下文。

自动结果见 `judging/scores/summary.json`（一键模式）或 `scores/summary.json`（judge 模式）。同级 `primary_transcripts.json`、`gpt_transcripts.json`、`para_transcripts.json`、`arbitrator_transcripts.json` 保存原始转写及响应；`target_evidence.json` 保存提取结果、金标匹配及仲裁结论；`transcription_summary.json` 给出逐目标准确率、覆盖率、未知原因及仲裁数量。按题分数与逐目标分数分别查看。

`runs/transcription_cache` 按音频、模型、配置、提示词源码校验值缓存成功转写，重复音频不会重复收费；失败不缓存。中断的 `judge` 可用原命令加 `--resume` 恢复，要求配置、数据、代码和预测一致。已经完成的结果不覆盖，离线重评分另建目录：

```cmd
python -m speech_bench.cli main-language score --dataset data/main_language/questions.json --run runs/main_auto/predictions --reviews runs/main_auto/judging/judgments.json --output runs/main_rescored
```

此命令不调用任何模型，重放保存的目标判定；若修改金标，需要用新题库重新生成运行记录，不能用旧判定冒充重新匹配后的结果。协议记录为 `dual-transcription-arbitration-1.0`，基础按题公式仍为 `main-language-1.0`。工具和问答继续程序比较；提醒 `content` 仅措辞不同的语义等价仍保留待复核，未加入文本裁判。

---

# 主语言评测 v1

统一入口为 `python -m speech_bench.cli`。在工程根目录执行 `python -m pip install -e .` 更新入口。原 `paraling-bench` 和 `python -m paraling_bench.cli` 保持兼容。

| 模块 | 入口 | 状态 |
| --- | --- | --- |
| 主语言 | `main-language` | 227题，读法98／工具30／问答99 |
| 副语言表达 | `expression` | 转交既有评测，原参数和评分不变 |
| 副语言理解 | `understanding` | 尚未实现，明确报错，不生成占位分数 |

```cmd
python -m speech_bench.cli list
python -m speech_bench.cli main-language validate --dataset data/main_language/questions.json
python -m speech_bench.cli expression run --dataset data/questions.jsonl --specs data/checks.json --config configs/run.example.json --output runs/expression_new --mode complex
```

## 题库和输入音频

随代码附带审核修订版227题的JSON，保留来源、许可和标注。ID不连续是删除题后的正常结果。后续修改Excel后可重新导入，必须使用含完整工具定义的修订表，导入不会猜测缺失字段：

```cmd
python -m speech_bench.cli main-language prepare --workbook "修订后的题库.xlsx" --output data/main_language/questions_new.json
```

工具30题和问答99题使用问题输入音频，按 `T001.wav`、`Q001.wav` 命名。可用上文 `prepare_input_audio` 合成，也可人工录制；音频目录由 `input_audio_dir` 指定，相对路径以配置文件所在目录为准。音频与文本的一致性需验收，程序只检查WAV结构、非静音及校验值。

读法98题的输入是文本，输出为被测模型生成的WAV。工具题输出调用JSON，问答输出A—D。评测服务不接收工具和问答的题干转写、答案或审核意见。

## 被测模型适配程序

复制 `configs/main_language.example.json`，填写模型版本及适配程序命令。沿用现有JSON标准输入／输出协议，每题启动一次程序；命令与返回的相对音频路径以执行时工程目录为准。日志写标准错误，标准输出只写一个JSON对象。密钥通过环境变量读取，不写入配置或输出。配置与响应会存入运行记录。

程序接收公共字段 `id`、`task`、`parameters`，加上：

| task | 模型可见字段 | 适配程序返回 |
| --- | --- | --- |
| reading | `text`、`instruction`、`context` | `{"status":"ok","audio_path":"predictions/R001.wav"}` |
| tools | `audio_path`、`tools`（完整工具及参数）、`context`（固定参考时间）、`instruction` | `{"status":"ok","calls":[{"name":"start_timer","arguments":{"seconds":90}}]}` |
| qa | `audio_path`、`options`（A—D文本）、`instruction` | `{"status":"ok","answer":"A"}` |

拒答统一返回 `{"status":"refused"}`。适配接口本身与厂商无关，当前已提供 `gpt_tasks` 支持三类任务，其他模型可替换命令接入。主语言的日期按题库给定的2026-11-18参考时间，不使用运行当日日期。

```cmd
python -m speech_bench.cli main-language run --dataset data/main_language/questions.json --config configs/main_language.example.json --output runs/main_first --ids R001,T001,Q001
```

省略 `--ids` 运行全部题。新实验使用新目录；原命令加 `--resume` 继续尚未保存结果的题。已有失败记录也会保留，需要重试时新建运行。续跑必须匹配题库、配置、输入音频及代码校验值。

## 可选人工抽查和独立评分

如需校准或审计，可将 `reviews.template.json` 复制为 `reviews.json`，根据其中的音频路径听评。逐目标修改 `targets` 的值：`pass` 正确、`fail` 错误、`unknown` 无法判断。`binding` 用于绑定原题及本次预测，不要修改。自动评测使用上文的 `judgments.json`，无需填写人工表。

工具调用仅提醒 `content` 措辞不同、其他字段全部相同的题也会进入该文件。核对是否语义等价后填写 `verdict` 为 `pass/fail/unknown`。预测改变后旧审核记录会被拒绝。

```cmd
python -m speech_bench.cli main-language score --dataset data/main_language/questions.json --run runs/main_first --reviews runs/main_first/reviews.json --output runs/main_first_scored
```

没有人工审核时省略 `--reviews`。评分仅读取保存的预测与审核，不调用模型或外部服务。

评分规则（经确认，`main-language-1.0`）：

- 读法按题判定：所有目标通过则正确，任一目标明确错误则错误，其余情况待审；另保留逐目标判断。本版只评分已标注目标，整句自然度、漏读等不另行计分。
- 问答严格匹配单个大写字母A—D，额外解释、空格或小写属于非法输出。
- 工具比较调用集合，忽略独立调用顺序，但保留调用次数。工具名、必填字段、参数类型均验证；不接受额外字段。数值和字符串不互换。整体取消对应空数组。提醒内容等价情况由人工复核。
- 准确率的分母为已可评分题数。缺失、拒答、调用失败、输入音频缺失／无效、非法输出、待审核分别列出；覆盖率为可评分数／所选题总数。零道可评分时准确率为null，不能解释为0分或满分。
- 按模块及细分类汇总，不合成主语言总分，也不与副语言表达合分。副语言表达原有失败计零规则保持原样，因此两部分的原始分母口径不同。

`predictions.jsonl` 保存逐题预测，每题目录有模型输入、响应和错误状态，读法音频复制进运行目录并计算校验值。`summary.json` 给出覆盖率与各状态数量；独立评分另保存 `results.jsonl`。`manifest.json` 保存数据、输入音频、配置和源码校验值；Git提交不可获取时明确为null。外部服务和随机采样不能保证逐字复现。

## 离线验证

```cmd
python -m unittest discover -s tests -v
```

测试使用模拟适配响应及临时音频，覆盖三类任务、双路一致与冲突仲裁、缓存、未知金标跳过、重试、错误处理、答案隔离、续跑及独立评分，不调用付费服务。不代表已验证真实模型识别准确率。
