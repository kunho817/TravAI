@echo off
setlocal EnableExtensions
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSROOT=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
if exist "%VSWHERE%" for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -version "[17,18)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
set "VCVARS=%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
set "CUDA=%CUDA_PATH_V12_9%"
if not defined CUDA set "CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist "%VCVARS%" (echo Missing VS 2022 x64 C++ tools 1>&2 & exit /b 1)
if not exist "%CUDA%\bin\nvcc.exe" (echo Missing CUDA 12.9 1>&2 & exit /b 1)
call "%VCVARS%" || exit /b 1
pushd "%~dp0" || exit /b 1
"%CUDA%\bin\nvcc.exe" -std=c++17 -O3 --use_fast_math -arch=sm_86 -allow-unsupported-compiler -Xcompiler=/utf-8,/EHsc,/O2 travai_poc.cu ..\cuda_kernels\w4a16_moe.cu -lcublas -o travai_poc.exe
set "RC=%errorlevel%"
popd
exit /b %RC%
