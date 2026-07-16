@echo off
title CDQ 0301 Chatbot
cd /d "%~dp0"

echo ============================================
echo   CDQ 0301 RAG Chatbot - Launching...
echo ============================================
echo.

:: Start px-proxy in background
echo [1/2] Starting proxy (px-proxy)...
start /b "" ".venv\Scripts\px.exe" 2>nul
timeout /t 3 /nobreak >nul

:: Launch the chatbot GUI
echo [2/2] Starting chatbot GUI...
".venv\Scripts\python.exe" main.py --gui

:: When the GUI closes, stop px-proxy
echo.
echo Shutting down proxy...
taskkill /f /im px.exe >nul 2>&1
exit
