# Capture the hardware/software environment for the report's Methodology section.
# Run from the repo root in PowerShell (after scripts\build.ps1):
#   powershell -ExecutionPolicy Bypass -File scripts\capture_env.ps1
param([string]$OutFile = "data\env\environment.txt")
New-Item -ItemType Directory -Force -Path (Split-Path $OutFile) | Out-Null

function Section($title, $script) {
    "`n===== $title =====" | Out-File $OutFile -Append -Encoding utf8
    try { & $script | Out-String | Out-File $OutFile -Append -Encoding utf8 }
    catch { "(failed: $_)" | Out-File $OutFile -Append -Encoding utf8 }
}

"Captured: $(Get-Date -Format s)" | Out-File $OutFile -Encoding utf8

Section "Computer"  { Get-CimInstance Win32_ComputerSystem | Format-List Manufacturer, Model, TotalPhysicalMemory }
Section "CPU"       { Get-CimInstance Win32_Processor | Format-List Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, CurrentClockSpeed, L2CacheSize, L3CacheSize }
Section "CPU caches (KB per instance; Level 3=L1, 4=L2, 5=L3)" { Get-CimInstance Win32_CacheMemory | Format-Table Purpose, Level, InstalledSize, Associativity -AutoSize }
Section "Memory modules" { Get-CimInstance Win32_PhysicalMemory | Format-Table Manufacturer, Capacity, Speed, ConfiguredClockSpeed -AutoSize }
Section "OS"        { Get-CimInstance Win32_OperatingSystem | Format-List Caption, Version, BuildNumber, OSArchitecture, FreePhysicalMemory }
Section "Power plan (frequency policy on Windows)" { powercfg /getactivescheme }
Section "Processor power settings of the active plan (min/max processor state, boost)" {
    powercfg /query SCHEME_CURRENT SUB_PROCESSOR | Select-String -Pattern "Power Setting Name|Current AC Power Setting Index|Current DC Power Setting Index"
}
Section "On battery or AC" { Get-CimInstance Win32_Battery | Format-List BatteryStatus, EstimatedChargeRemaining }
Section "Free disk space" { Get-Volume | Where-Object DriveLetter | Format-Table DriveLetter, FileSystem, Size, SizeRemaining -AutoSize }
Section "Benchmark binary (--info: compiler, flags, SMT topology)" {
    if (Test-Path build\spmm_bench.exe) { & build\spmm_bench.exe --info } else { "build\spmm_bench.exe not built yet" }
}
Section "Build flags" { if (Test-Path data\env\build.txt) { Get-Content data\env\build.txt } else { "run scripts\build.ps1 first" } }
Section "Python" { python --version; python -c "import numpy, pandas, matplotlib; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'matplotlib', matplotlib.__version__)" }
Write-Host "Wrote $OutFile"
