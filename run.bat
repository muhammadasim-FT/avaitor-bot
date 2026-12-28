@echo off
rem Opens the game in Chrome and observes it. No bets are placed.
cd /d "%~dp0"
".venv\Scripts\python.exe" main.py --observe --open "https://pk.1xbet.com/en/slots/game/52358/aviator" %*
