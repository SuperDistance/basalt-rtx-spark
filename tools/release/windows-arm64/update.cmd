@echo off
rem Upgrades this basalt-rtx-spark install to the latest release: update.py finds it on GitHub, downloads and checks
rem the ZIP and unpacks it beside this folder; then the new folder's setup.cmd runs in a window of its own, so this one
rem can close and the earlier install can be cleaned up. "update.cmd --pre" also offers pre-releases.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The server's Python environment is missing: run setup.cmd first, or download the latest release from
  echo   https://github.com/SuperDistance/basalt-rtx-spark/releases
  goto fail
)
".venv\Scripts\python.exe" update.py %* || goto fail
if not exist "update-next.txt" goto done
set /p NEXT=<"update-next.txt"
del "update-next.txt" >nul 2>&1
if not exist "%NEXT%\setup.cmd" goto done
start "Basalt RTX Spark setup" /D "%NEXT%" cmd /c setup.cmd
exit /b 0

:done
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b 0

:fail
echo %cmdcmdline% | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b 1
