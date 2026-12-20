$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '../..')
try {
    . ./sf19/sources.ps1
    New-Item -ItemType Directory -Force -Path .local/distill | Out-Null
    g++ -std=c++17 -O3 -DNDEBUG -march=native -pthread @sfFlags -I. nnue/distill/label.cpp bitboard.cpp position.cpp movegen.cpp nnue.cpp @sfSources -o .local/distill/label.exe
    if ($LASTEXITCODE) { throw 'Failed to build offline evaluator' }
} finally { Pop-Location }
