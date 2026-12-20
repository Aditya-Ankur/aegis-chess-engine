param(
    [int]$Hidden = 512,
    [string]$Binary = "",
    [string]$Cxx = "g++"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $Root
try {
    $OutDir = if ($env:TEMP) { $env:TEMP } else { [System.IO.Path]::GetTempPath() }

    # Pick a working Python executable (avoid the Windows Store python3 stub).
    $Py = $null
    foreach ($cand in @("python", "python3", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) {
            & $cand -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) { $Py = $cand; break }
        }
    }

    if ([string]::IsNullOrEmpty($Binary)) {
        $Binary = Join-Path $OutDir "aegis_test_build.exe"
        & (Join-Path $Root "build.ps1") -Out $Binary -Hidden $Hidden -Cxx $Cxx
    }

    Write-Host "== perft (move generator) =="
    $perftOut = & $Binary test 4
    if ($LASTEXITCODE -ne 0) { $perftOut | Write-Host; throw "perft failed" }
    $perftOut | Select-Object -Last 2 | Write-Host

    foreach ($t in @("pseudo_test", "hash_test", "rep_test")) {
        Write-Host "== $t =="
        $exe = Join-Path $OutDir "$t.exe"
        & $Cxx -std=c++17 -O2 -I. "tests/$t.cpp" bitboard.cpp position.cpp movegen.cpp -o $exe
        if ($LASTEXITCODE -ne 0) { throw "compile failed for $t" }
        & $exe
        if ($LASTEXITCODE -ne 0) { throw "$t failed" }
    }

    $hasNumpy = $false
    if ($Py) {
        & $Py -c "import numpy" 2>$null
        $hasNumpy = ($LASTEXITCODE -eq 0)
    }

    if ($hasNumpy) {
        Write-Host "== nnue_test (v1, v2, v3 + mid-run net switch) =="
        $randV3 = Join-Path $OutDir "random_v3.bin"
        & $Py nnue/make_random_net.py $randV3 --v3 --hidden 1024 --seed 23 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "make_random_net.py v3 failed" }
        $randV1 = Join-Path $OutDir "random_v1_$Hidden.bin"
        $randV2S = Join-Path $OutDir "random_v2_screlu_1024.bin"
        $randV2P = Join-Path $OutDir "random_v2_pairwise_1024.bin"
        & $Py nnue/make_random_net.py $randV1 $Hidden | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "make_random_net.py v1 failed" }
        & $Py nnue/make_random_net.py $randV2S --v2 --hidden 1024 --arch screlu --seed 7 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "make_random_net.py v2 screlu failed" }
        & $Py nnue/make_random_net.py $randV2P --v2 --hidden 1024 --arch pairwise --seed 11 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "make_random_net.py v2 pairwise failed" }

        $nnueExe = Join-Path $OutDir "nnue_test.exe"
        & $Cxx -std=c++17 -O2 -march=native "-DNNUE_HIDDEN=$Hidden" -I. tests/nnue_test.cpp bitboard.cpp position.cpp movegen.cpp nnue.cpp -o $nnueExe
        if ($LASTEXITCODE -ne 0) { throw "compile failed for nnue_test" }
        & $nnueExe $randV1 $randV2S $randV2P $randV3 $randV1
        if ($LASTEXITCODE -ne 0) { throw "nnue_test failed" }

        Write-Host "== check_net.py parity (v2 screlu & pairwise on sweetspot_50.epd) =="
        & $Py nnue/check_net.py --engine $Binary --net $randV2S --epd tests/sweetspot_50.epd
        if ($LASTEXITCODE -ne 0) { throw "check_net.py v2 screlu failed" }
        & $Py nnue/check_net.py --engine $Binary --net $randV2P --epd tests/sweetspot_50.epd
        if ($LASTEXITCODE -ne 0) { throw "check_net.py v2 pairwise failed" }
        & $Py nnue/check_net.py --engine $Binary --net $randV3 --epd tests/sweetspot_50.epd
        if ($LASTEXITCODE -ne 0) { throw "check_net.py v3 failed" }

        if (Test-Path "nn.bin") {
            Write-Host "== nn.bin parity check (sweetspot_50.epd) =="
            & $Py nnue/check_net.py --engine $Binary --net nn.bin --epd tests/sweetspot_50.epd
            if ($LASTEXITCODE -ne 0) { throw "nn.bin parity check failed" }
        }
    } else {
        Write-Host "== nnue_test skipped (python/numpy not available) =="
    }

    Write-Host "== bench 8 (classical eval fingerprint; current params.h baseline: nodes 115494) =="
    $b8 = & $Binary bench 8 | Select-Object -Last 1
    Write-Host $b8

    Write-Host "== bench 10 (classical eval speed) =="
    $b10 = & $Binary bench 10 | Select-Object -Last 1
    Write-Host $b10

    if ($Py -and (Test-Path "nn.bin")) {
        Write-Host "== Kiwipete depth 12 (NNUE baseline) =="
        $kpScript = @"
import subprocess
p = subprocess.Popen([r'$Binary'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
p.stdin.write('uci\nisready\nsetoption name EvalFile value nn.bin\nposition fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\ngo depth 12\n')
p.stdin.flush()
while True:
    l = p.stdout.readline()
    if not l:
        break
    s = l.strip()
    if s.startswith('info string') or s.startswith('info depth 12 ') or s.startswith('bestmove'):
        print(s)
    if s.startswith('bestmove'):
        break
p.stdin.write('quit\n')
p.stdin.flush()
p.wait(5)
"@
        $kpScript | & $Py -
        if ($LASTEXITCODE -ne 0) { throw "Kiwipete benchmark failed" }
    }
} finally {
    Pop-Location
}
