@echo off
rem Builds cs_runner.exe next to this script (x64, Release).
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cl /nologo /O2 /EHsc /W3 cs_runner.cpp /Fe:cs_runner.exe /link /SUBSYSTEM:CONSOLE
