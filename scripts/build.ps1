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

# The bundled MinGW's bin folder must be on PATH while compiling (as/ld live there) and for DLLs at run time.
$env:PATH = (Split-Path $Gxx) + ";" + $env:PATH
New-Item -ItemType Directory -Force -Path build | Out-Null

# -Wa,-muse-unaligned-vector-move: MinGW only aligns the stack to 16 bytes, AVX spills need 32 -> crash without it.
$common = @("-std=c++17", "-mavx2", "-mfma", "-Wa,-muse-unaligned-vector-move", "-Wall")
$optMain = @("-O3", "-fno-tree-vectorize")
$optAuto = @("-O3")
$binDir = Split-Path $Gxx

# Link variants, tried in order until one builds AND starts. Some MinGW builds (e.g. CLion 2026's GCC 15) have
# static runtime libraries that do not link together with -static -pthread; then we link the runtime as DLLs and
# copy those DLLs next to the .exe so it runs from any terminal.
$variants = @(
    @{ name = "static";              link = @("-static");                                 dlls = @() },
    @{ name = "static-libstdc++";    link = @("-static-libgcc", "-static-libstdc++");     dlls = @("libwinpthread-1.dll") },
    @{ name = "dynamic + local DLLs"; link = @();                                          dlls = @("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll") }
)

function Build-One($opt, $link, $hdrName, $flagsText, $out) {
    $root = (Get-Location).Path
    [IO.File]::WriteAllText("$root\build\$hdrName", "#define BUILD_FLAGS `"$flagsText`"`n")
    $gargs = $opt + $common + @("-include", "build/$hdrName", "src\spmm_bench.cpp", "-o", $out) + $link
    if (Test-Path $out) { Remove-Item $out -Force }
    & $Gxx @gargs | Out-Host
    return (($LASTEXITCODE -eq 0) -and (Test-Path $out))
}

$chosen = $null
foreach ($v in $variants) {
    Write-Host "`n--- trying link variant: $($v.name) ---"
    foreach ($d in $v.dlls) { if (Test-Path "$binDir\$d") { Copy-Item "$binDir\$d" build\ -Force } }
    $flagsMain = (($optMain + $common + $v.link) -join " ")
    if (-not (Build-One $optMain $v.link "flags_main.h" $flagsMain "build\spmm_bench.exe")) { continue }
    & build\spmm_bench.exe --info | Out-Host
    if ($LASTEXITCODE -ne 0) { Write-Host "built but does not start (exit $LASTEXITCODE)"; continue }
    $chosen = $v
    break
}
if (-not $chosen) { Write-Error "all link variants failed - send the messages above"; exit 1 }
Write-Host "`nOK: main binary built with link variant '$($chosen.name)'"

$flagsAuto = (($optAuto + $common + $chosen.link) -join " ")
if (-not (Build-One $optAuto $chosen.link "flags_autovec.h" $flagsAuto "build\spmm_bench_autovec.exe")) {
    Write-Warning "autovec binary failed to build; the 'autovec' stage will be skipped"
}

# record the exact compiler + flags for the report
New-Item -ItemType Directory -Force -Path data\env | Out-Null
@("compiler_path: $Gxx", "compiler: $((& $Gxx --version | Select-Object -First 1))",
  "flags_main: $flagsMain", "flags_autovec: $flagsAuto") | Out-File data\env\build.txt -Encoding utf8
Write-Host "Built build\spmm_bench.exe and build\spmm_bench_autovec.exe (details in data\env\build.txt)"
