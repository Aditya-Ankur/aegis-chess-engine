param(
    [string]$Out = "chess.exe",
    [int]$Hidden = 512,
    [string]$Cxx = "g++",
    [switch]$Run4,
    [switch]$Phase1,
    [switch]$V3,
    [switch]$V3E4,
    [switch]$Syzygy,
    [switch]$SF19,
    [switch]$Distill
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Push-Location $Root
try {
    $Srcs = @(
        "main.cpp", "bitboard.cpp", "position.cpp", "movegen.cpp",
        "eval.cpp", "see.cpp", "tt.cpp", "movepick.cpp",
        "search.cpp", "uci.cpp", "nnue.cpp", "datagen.cpp", "params.cpp"
    )
    $Flags = @(
        "-std=c++17", "-O3", "-march=native", "-DNDEBUG",
        "-DNNUE_HIDDEN=$Hidden", "-Wall", "-Wextra", "-pthread"
    )
    if ($Distill) {
        if ($SF19 -or $V3E4 -or $Run4 -or $Phase1 -or $V3) { throw "Select one release target." }
        $V3E4 = $Syzygy = $true
        $Flags += "-DAEGIS_DISTILL_130M"
    }
    if ($SF19) {
        . .\sf19\sources.ps1
        $Flags += $sfFlags
        $Srcs += $sfSources
        $V3E4 = $Syzygy = $true
        if ((Get-FileHash -LiteralPath "nn-1a298aa575a0.nnue" -Algorithm SHA256).Hash -ne "1A298AA575A085434D29027978DC36867FE9C5BCEA9376654B7A8EBA1E52DFC2") {
            throw "Stockfish 19 network checksum failed"
        }
    }
    if ($Syzygy) {
        $Flags += @("-DAEGIS_SYZYGY", "-Ithird_party/fathom")
        $Srcs += @("syzygy.cpp", "third_party/fathom/tbprobe.c")
        if ($V3E4 -and -not $PSBoundParameters.ContainsKey("Out")) {
            $Out = if ($Distill) { "Aegis-Distill-130M.exe" } elseif ($SF19) { "Aegis-SF19-NNUE.exe" } else { "Aegis-V3-E4-Endgame.exe" }
        }
    }
    if (@(@($Run4, $Phase1, $V3, $V3E4) | Where-Object { $_ }).Count -gt 1) { throw "Select one release target." }
    if ($Run4 -or $Phase1 -or $V3 -or $V3E4) {
        # MinGW GCC 15+ supports #embed in C++17 mode.
        if (-not $PSBoundParameters.ContainsKey("Out") -and -not ($V3E4 -and $Syzygy)) {
            $Out = if ($V3E4) { "Aegis-V3-E4-Fast.exe" } elseif ($V3) { "Aegis-V3.exe" } elseif ($Phase1) { "Aegis-Phase1.exe" } else { "Aegis-Run4.exe" }
        }
        if ($Phase1) { $Flags += "-DAEGIS_PHASE1" }
        if ($V3) { $Flags += "-DAEGIS_V3" }
        $Network = "nn_run4.bin"
        $Expected = "7816B62040BA7FD7D09142EB126E88B80F3BEE861168EB833AAF69D4E153BE08"
        if ($Distill) {
            $Network = "nn_best_distill.bin"
            $Expected = "A1A57CE5D5E6B066100C4DC54DC22093B532C049FB47A442EED8741C9E39A099"
        } elseif ($V3E4) {
            $Flags += "-DAEGIS_V3_E4"
            $Network = "nn_best_v3.bin"
            $Expected = "3AEDD9207F8E796B1AEA01702865FF5EEDD0ACAF75AE3EA2DBF3511372268810"
        }
        if ((Get-FileHash -LiteralPath $Network -Algorithm SHA256).Hash -ne $Expected) {
            throw "$Network differs from the verified network"
        }
        $Flags += @("-DAEGIS_RUN4", "-static", "-s")
    }
    if ($Distill) {
        Write-Host "Building $Out (embedded Aegis 130M, 1024 units, Syzygy) with $Cxx..."
    } elseif ($SF19) {
        Write-Host "Building $Out (Stockfish 19 NNUE 1024, embedded V3 1024, V1 $Hidden) with $Cxx..."
    } else {
        Write-Host "Building $Out (HIDDEN=$Hidden) with $Cxx..."
    }
    & $Cxx @Flags @Srcs -o $Out
    if ($LASTEXITCODE -ne 0) {
        throw "Build failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built $Out"
} finally {
    Pop-Location
}
