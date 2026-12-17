@echo off
rem Build the engine yourself: git clone https://github.com/cobra91/Strata-DualGPU next to this file, git checkout a5233a6, git apply ..\cuda12-green-ctx.patch, then run this from a normal prompt (Visual Studio 2022 Build Tools, CMake, Ninja, CUDA 12.9).
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if "%CUDA%"=="" set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9
set PATH=%CUDA%\bin;%PATH%
set B=%~dp0out
cmake -G Ninja -S %~dp0Strata-DualGPU\engine -B %B% -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_EXPERIMENTAL_SM60=ON ^
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=70-real;86-real -DCUDAToolkit_ROOT="%CUDA%" -DCMAKE_CUDA_COMPILER="%CUDA%\bin\nvcc.exe" || exit /b 1
cmake --build %B% --target strata -j 16 || exit /b 1
copy /y "%CUDA%\bin\cudart64_12.dll" %B%\ >nul
copy /y "%CUDA%\bin\cublas64_12.dll" %B%\ >nul
copy /y "%CUDA%\bin\cublasLt64_12.dll" %B%\ >nul
echo BUILD OK
