@echo off
rem MORPHISTO launcher: activates the conda env, opens JupyterLab in the pipeline
rem notebooks' folder on the landing page. Close this window (or press Ctrl+C
rem twice) to stop the Jupyter server.
rem   MORPHISTO_ENV  the conda env (default: morphisto)
rem   CONDA_ROOT     the conda installation (default: %USERPROFILE%\miniconda3, then anaconda3)
title MORPHISTO - JupyterLab
setlocal

if not defined MORPHISTO_ENV set "MORPHISTO_ENV=morphisto"
if not defined CONDA_ROOT (
    if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
        set "CONDA_ROOT=%USERPROFILE%\miniconda3"
    ) else (
        set "CONDA_ROOT=%USERPROFILE%\anaconda3"
    )
)

call "%CONDA_ROOT%\Scripts\activate.bat" %MORPHISTO_ENV%
if errorlevel 1 (
    echo Could not activate the conda env "%MORPHISTO_ENV%" from "%CONDA_ROOT%".
    echo Create it with: conda env create -f environment.yml
    pause
    exit /b 1
)

rem the notebooks, next to this launcher's folder
cd /d "%~dp0..\notebooks\morphisto"

rem The notebooks' look (text, code and results in muted colours): landing\morphisto.css,
rem loaded as custom.css only by this JupyterLab (--LabApp.custom_css=True)
if not exist "%USERPROFILE%\.jupyter\custom" mkdir "%USERPROFILE%\.jupyter\custom"
copy /y "landing\morphisto.css" "%USERPROFILE%\.jupyter\custom\custom.css" >nul

jupyter lab --LabApp.custom_css=True "00_MORPHISTO.ipynb"

pause
