@echo off
rem Starts the server of a basalt-rtx-spark release the way upstream Basalt runs a release archive:
rem bin\basalt.exe serve --config basalt_config.json, with the .venv beside bin\ as the server's Python and the CUDA
rem libraries in bin\. Arguments go to the server, for example "start.cmd --port 8081". Stop it with Ctrl+C.
rem A first start whose pack is missing, or "start.cmd --setup", runs onboard.py: it reads this machine's memory and
rem GPU share, recommends a model, quant and port, writes basalt_config.json and offers the download.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The server's Python environment is missing: run setup.cmd first.
  goto fail
)
rem once a day, one line when a newer release is out (update.cmd installs it); silent offline
".venv\Scripts\python.exe" update.py --notice
set "ARGS=%*"
set "SETUP="
if /i "%~1"=="--setup" set "SETUP=1"
if defined SETUP set "ARGS=%ARGS:*--setup=%"
if not defined SETUP ".venv\Scripts\python.exe" onboard.py --check || set "SETUP=1"
if defined SETUP ".venv\Scripts\python.exe" onboard.py || goto fail
rem every pack basalt_config.json names must exist before the engine starts loading
".venv\Scripts\python.exe" onboard.py --check || goto fail
for /f "usebackq tokens=1,2,3" %%A in (`".venv\Scripts\python.exe" onboard.py --info`) do (
  set "ALIAS=%%A"
  set "PORT=%%B"
  set "UNCENSORED=%%C"
)
echo Starting the server with "%ALIAS%". When it prints "weights loaded", open http://127.0.0.1:%PORT%/ in a browser,
echo or point an OpenAI or Anthropic client at http://127.0.0.1:%PORT%/v1 with the model "%ALIAS%".
if not "%UNCENSORED%"=="-" echo The same model also answers as "%UNCENSORED%": that name runs it with the refusal vector, without refusals.
echo To change the model or its settings later: start.cmd --setup. To upgrade to the latest release: update.cmd
"bin\basalt.exe" serve --config basalt_config.json %ARGS%
if errorlevel 1 goto fail
exit /b 0

:fail
rem a double-clicked window closes on exit: keep it open so the message can be read
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b 1
