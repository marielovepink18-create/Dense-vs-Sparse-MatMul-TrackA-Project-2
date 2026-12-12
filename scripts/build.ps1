# Build the benchmark on Windows with MinGW g++ (the one bundled with CLion works).
# Run from the repo folder:
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -Gxx "C:\path\to\g++.exe"
# Produces:
#   build\spmm_bench.exe          main binary: -O3 -fno-tree-vectorize (scalar kernels stay scalar; SIMD = intrinsics)
#   build\spmm_bench_autovec.exe  same source with auto-vectorization ON (only used by the 'autovec' pitfall stage)
param([string]$Gxx = "")

function Find-Gxx {
    $cmd = Get-Command g++ -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $roots = @("C:\Program Files\JetBrains", "C:\Program Files (x86)\JetBrains",
               "$env:LOCALAPPDATA\Programs", "$env:LOCALAPPDATA\JetBrains\Toolbox\apps")
    foreach ($r in $roots) {
        if (-not (Test-Path $r)) { continue }
        $hit = Get-ChildItem -Path $r -Filter g++.exe -Recurse -ErrorAction SilentlyContinue |
               Where-Object { $_.FullName -match "mingw" } | Sort-Object FullName -Descending | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    foreach ($p in @("C:\msys64\ucrt64\bin\g++.exe", "C:\msys64\mingw64\bin\g++.exe", "C:\MinGW\bin\g++.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

if ($Gxx -eq "") { $Gxx = Find-Gxx }
if (-not $Gxx -or -not (Test-Path $Gxx)) {
    Write-Error "g++ not found. In CLion it is usually under <CLion folder>\bin\mingw\bin\g++.exe. Pass it with -Gxx."
    exit 1
}
Write-Host "Using $Gxx"
& $Gxx --version | Select-Object -First 1

# The bundled MinGW's bin folder must be on PATH while compiling (as/ld live there).
$env:PATH = (Split-Path $Gxx) + ";" + $env:PATH
New-Item -ItemType Directory -Force -Path build | Out-Null

# -Wa,-muse-unaligned-vector-move: MinGW only aligns the stack to 16 bytes, AVX spills need 32 -> crash without it.
# -static: the .exe does not need MinGW's DLLs on PATH at run time.
$common = @("-std=c++17", "-mavx2", "-mfma", "-static", "-pthread", "-Wa,-muse-unaligned-vector-move", "-Wall")
$main   = @("-O3", "-fno-tree-vectorize") + $common
$auto   = @("-O3") + $common

$flagsMain = ($main -join " ")
$flagsAuto = ($auto -join " ")
# The flags string is passed to the program through a tiny generated header (PowerShell mangles quotes inside -D"...").
$root = (Get-Location).Path
[IO.File]::WriteAllText("$root\build\flags_main.h", "#define BUILD_FLAGS `"$flagsMain`"`n")
[IO.File]::WriteAllText("$root\build\flags_autovec.h", "#define BUILD_FLAGS `"$flagsAuto`"`n")
& $Gxx @main -include build/flags_main.h src\spmm_bench.cpp -o build\spmm_bench.exe
if ($LASTEXITCODE -ne 0) { Write-Error "build failed"; exit 1 }
& $Gxx @auto -include build/flags_autovec.h src\spmm_bench.cpp -o build\spmm_bench_autovec.exe
if ($LASTEXITCODE -ne 0) { Write-Error "autovec build failed"; exit 1 }

# record the exact compiler + flags for the report
New-Item -ItemType Directory -Force -Path data\env | Out-Null
@("compiler_path: $Gxx", "compiler: $((& $Gxx --version | Select-Object -First 1))",
  "flags_main: $flagsMain", "flags_autovec: $flagsAuto") | Out-File data\env\build.txt -Encoding utf8
Write-Host "Built build\spmm_bench.exe and build\spmm_bench_autovec.exe (details in data\env\build.txt)"
