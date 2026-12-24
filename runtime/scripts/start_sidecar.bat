@echo off
setlocal
for %%I in ("%~dp0..") do set "RT=%%~fI"
set "GSV_G2PW_MODEL=%RT%\frontend_models\g2pw"
set "GSV_BERT_DIR=%RT%\frontend_models\bert_tokenizer"
set "NLTK_DATA=%RT%\frontend_models\nltk_data"
set "GSV_FAST_LANGDETECT=%RT%\frontend_models\fast_langdetect"
set "PYTHONIOENCODING=utf-8"
if "%GSV_G2P_WORKERS%"=="" set "GSV_G2P_WORKERS=1"
"%RT%\py\python.exe" "%RT%\frontend\text_sidecar.py" --host 127.0.0.1 --port 9882
