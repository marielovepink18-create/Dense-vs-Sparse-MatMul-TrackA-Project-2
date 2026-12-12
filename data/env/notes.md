# Environment notes (fill in by hand)

- Laptop plugged in during all runs: yes (battery status 2 = on AC in environment.txt)
- Power plan: HP Recommended (min processor state 5%, max 100%)
- Other programs closed (browser, OneDrive sync, games): <<yes/no>>
- Windows Defender real-time protection: <<on/off>>
- Did the laptop get hot / fan loud during the runs: <<...>>
- Free disk space before the runs: about 9.1 GB on C:

## Commands run, in order
1. pip install -r requirements.txt
2. powershell -ExecutionPolicy Bypass -File scripts\build.ps1   (failed twice: PowerShell -D quoting, then GCC 15 static link; script fixed, third run OK with static-libstdc++ variant)
3. powershell -ExecutionPolicy Bypass -File scripts\capture_env.ps1
4. build\spmm_bench.exe --test   (PASSED)
5. python scripts\run_experiments.py --profile quick
6. python -X utf8 scripts\parse_results.py
7. python -X utf8 scripts\analyze_plots.py
