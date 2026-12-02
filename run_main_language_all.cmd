@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto :missing_python
if not defined OPENAI_API_KEY goto :missing_key
set "ALL_RUN=runs\gpt_main_all_%RANDOM%_%RANDOM%"
echo Output directory: %ALL_RUN%
echo Keep this window open. API calls may incur charges.

for /L %%R in (1,1,3) do (
  echo Preparing question audio, round %%R of 3...
  ".venv\Scripts\python.exe" -m speech_bench.prepare_input_audio --dataset data/main_language/questions.json --output data/main_language/input_audio --resume
  if errorlevel 1 goto :failed
  ".venv\Scripts\python.exe" -c "import json,sys; s=json.load(open('data/main_language/input_audio/summary.json',encoding='utf-8')); print('Remaining question IDs:',s['remaining_ids']); sys.exit(0 if s['complete'] else 1)"
  if not errorlevel 1 goto :audio_ready
)
echo Question audio is still incomplete after 3 rounds. Evaluation was NOT started.
goto :failed

:audio_ready
echo Question audio is complete. Starting all 227 main-language samples...
".venv\Scripts\python.exe" -m speech_bench.cli main-language evaluate --dataset data/main_language/questions.json --config configs/main_language.gpt_all.example.json --output "%ALL_RUN%"
if errorlevel 1 goto :failed
if not exist "%ALL_RUN%\judging\scores\summary.json" goto :failed
echo Evaluation finished. Inspect coverage and errors in the result.
echo Results: %ALL_RUN%\judging\scores\summary.json
exit /b 0

:missing_python
echo ERROR: .venv\Scripts\python.exe was not found.
exit /b 1

:missing_key
echo ERROR: OPENAI_API_KEY is not set in this CMD window.
echo Set it in this window, then run this file again. Do not share your key.
exit /b 1

:failed
echo STOPPED: A step failed. This run must not be treated as complete.
echo Saved audio and prediction records have been retained.
echo If prediction generation started, do not restart blindly: inspect saved failures first.
exit /b 1
