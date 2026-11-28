#!/bin/sh
# Builds cmd_Decompiler (Release x64) into builds/x64/Release
cd "$(dirname "$0")"
"/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/MSBuild/Current/Bin/amd64/MSBuild.exe" HLSLDecompiler/cmd_Decompiler/cmd_Decompiler.vcxproj -p:Configuration=Release -p:Platform=x64 -p:SolutionDir="$(cygpath -w "$PWD")\\" -m -v:m -nologo 2>&1 | grep -E "error|warning C4|-> " | grep -v "^ *Copy" | head -30
