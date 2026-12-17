@echo off
rem Runs the community benchmark of the model basalt_config.json names (bench.py: basalt-bench --community, about ten
rem minutes, with the GPU's power logged beside it), saves it in bench-results\ and opens a new post in the repository's
rem Benchmarks discussion with the result filled in. Stop the server first. "bench.cmd --no-open" only runs and saves.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The server's Python environment is missing: run setup.cmd first.
  goto fail
)
".venv\Scripts\python.exe" bench.py %* || goto fail
call :hold
exit /b 0

:fail
call :hold
exit /b 1

rem a double-clicked window closes on exit: keep it open so the result can be read
:hold
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b 0
