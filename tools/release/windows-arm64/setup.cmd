@echo off
rem One-time setup of a basalt-rtx-spark release on Windows on Arm64: checks the Visual C++ runtime and Python, makes the
rem server's .venv beside bin\, moves an earlier install's models and settings in (upgrade.py), then runs onboard.py: it
rem recommends a model, quant and port for this machine's memory and offers to download the pack into models\.  Run it
rem from the unzipped folder; to upgrade, extract the new release anywhere and run its setup.cmd.
setlocal
cd /d "%~dp0"

if not exist "%SystemRoot%\System32\msvcp140.dll" (
  echo The Microsoft Visual C++ runtime for ARM64 is missing. Install it, then run setup.cmd again:
  echo   https://aka.ms/vs/17/release/vc_redist.arm64.exe
  goto fail
)

rem Use the newest version supported by pyproject.toml that the launcher or PATH offers.
set "PY="
for %%V in (3.14 3.13 3.12) do if not defined PY (
  py -%%V -c "" >nul 2>&1
  if not errorlevel 1 set "PY=py -%%V"
)
if not defined PY (
  python -c "import sys; sys.exit(not ((3, 12) <= sys.version_info < (3, 15)))" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python 3.12 to 3.14 is needed: https://www.python.org/downloads/windows/ ^(the ARM64 installer^)
  goto fail
)

if not exist ".venv\Scripts\python.exe" (
  echo Making the server's Python environment in .venv ...
  %PY% -m venv .venv || goto fail
)
rem the packages uv.lock pins, into .venv (--inexact keeps uv and huggingface_hub beside them)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q uv huggingface_hub || goto fail
set "UV_PROJECT_ENVIRONMENT=%CD%\.venv"
".venv\Scripts\python.exe" -m uv sync --locked --inexact --no-progress || goto fail
echo Python environment ready.

rem an earlier install (beside this folder, in Downloads, Desktop or Documents): stop its server, move its models and
rem settings here (or share them) and ask whether to clean it up or leave it
".venv\Scripts\python.exe" upgrade.py || goto fail

rem pick the model, quant and port for this machine, write basalt_config.json and offer the pack's download
".venv\Scripts\python.exe" onboard.py || goto fail

:done
echo.
echo Setup done. Start the server with start.cmd; it prints the address and the model name.
echo To pick another model or change its settings later: start.cmd --setup. To upgrade: update.cmd
call :hold
exit /b 0

:fail
call :hold
exit /b 1

rem a double-clicked window closes on exit: keep it open so the message can be read
:hold
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b 0
