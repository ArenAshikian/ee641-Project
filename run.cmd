@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. Follow README.md setup instructions.
    exit /b 1
)
.venv\Scripts\python.exe -m chess_rl %*
exit /b %errorlevel%
