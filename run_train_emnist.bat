@echo off
cd /d %~dp0
call venv\Scripts\activate.bat
python src\train_emnist_balanced.py
pause