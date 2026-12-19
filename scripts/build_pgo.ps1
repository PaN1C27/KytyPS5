param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Generate", "Merge", "Use", "Verify")]
    [string]$Mode,

    [string]$Target = "kyty_emulator",
    [string]$SourceDir = "D:/Games/KytyPS5",
    [string]$BuildDir = "",
    [string]$ProfRawDir = "D:/Games/KytyPS5/_Build/windows/pgo/raw",
    [string]$ProfDataPath = "D:/Games/KytyPS5/_Build/windows/pgo/kyty.profdata",
    [string]$VcvarsPath = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [string]$ClangCl = "C:/Program Files/LLVM/bin/clang-cl.exe",
    [string]$LldLink = "C:/Program Files/LLVM/bin/lld-link.exe",
    [string]$Ninja = "C:/Program Files/Microsoft Visual Studio/18/Community/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe",
    [string]$Glslang = "D:/Games/KytyPS5/_Build/tools/glslang/bin/glslang.exe"
)

$ErrorActionPreference = "Stop"

function Resolve-LlvmProfdata {
    param([string]$ClangClPath)
    $clangDir = Split-Path -Parent $ClangClPath
    $candidate = Join-Path $clangDir "llvm-profdata.exe"
    if (Test-Path $candidate) {
        return $candidate
    }
    $cmd = Get-Command "llvm-profdata.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    throw "llvm-profdata.exe not found next to $ClangClPath or in PATH"
}

function Import-VcvarsEnvironment {
    param([string]$BatPath)
    if (-not (Test-Path $BatPath)) {
        throw "vcvars64.bat not found at $BatPath"
    }
    $lines = cmd /c "`"$BatPath`" >nul && set"
    if ($LASTEXITCODE -ne 0) {
        throw "vcvars64.bat failed with exit code $LASTEXITCODE"
    }
    foreach ($line in $lines) {
        $idx = $line.IndexOf('=')
        if ($idx -gt 0) {
            $name = $line.Substring(0, $idx)
            $val = $line.Substring($idx + 1)
            [System.Environment]::SetEnvironmentVariable($name, $val, "Process")
        }
    }
}

function Assert-PgoProfdataCompatible {
    param(
        [string]$LlvmProfdata,
        [string]$Path
    )
    if (-not (Test-Path $Path)) {
        throw "PGO profile file does not exist: $Path"
    }
    $item = Get-Item $Path
    if ($item.Length -le 0) {
        throw "PGO profile file is empty: $Path"
    }
    $output = & $LlvmProfdata show $Path 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "llvm-profdata show failed for $Path (exit $LASTEXITCODE):`n$($output -join "`n")"
    }
    $text = $output -join "`n"
    $match = [regex]::Match($text, "Total functions:\s*(\d+)")
    if (-not $match.Success -or [int64]$match.Groups[1].Value -le 0) {
        throw "PGO profile has zero profiled functions: $Path`n$text"
    }
    return [pscustomobject]@{
        Functions = [int64]$match.Groups[1].Value
        Bytes     = $item.Length
        Sha256    = (Get-FileHash -Algorithm SHA256 -Path $Path).Hash
        Summary   = $text
    }
}

function Invoke-PgoConfigureAndBuild {
    param(
        [string]$PgoMode,
        [string]$OutBuildDir,
        [string]$ProfilePath,
        [string]$BuildTarget,
        [bool]$BuildLauncher = $false
    )
    $launcherFlag = if ($BuildLauncher) { "ON" } else { "OFF" }
    $cmakeArgs = @(
        "-S", $SourceDir,
        "-B", $OutBuildDir,
        "-G", "Ninja",
        "-DCMAKE_MAKE_PROGRAM=$Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_C_COMPILER=$ClangCl",
        "-DCMAKE_CXX_COMPILER=$ClangCl",
        "-DCMAKE_LINKER=$LldLink",
        "-DCMAKE_C_COMPILER_LAUNCHER=",
        "-DCMAKE_CXX_COMPILER_LAUNCHER=",
        "-DKYTY_GLSLANG_VALIDATOR=$Glslang",
        "-DKYTY_BUILD_LAUNCHER=$launcherFlag",
        "-DCLANG_IWYU_EXE=NOTFOUND",
        "-DKYTY_PGO_MODE=$PgoMode"
    )
    if ($PgoMode -eq "USE") {
        $cmakeArgs += "-DKYTY_PGO_PROFILE_PATH=$ProfilePath"
    }
    Write-Host "[PGO] Configuring ($PgoMode) in $OutBuildDir ..."
    & cmake @cmakeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "CMake configure ($PgoMode) failed with exit code $LASTEXITCODE"
    }
    Write-Host "[PGO] Building target '$BuildTarget' ($PgoMode) ..."
    & cmake --build $OutBuildDir --target $BuildTarget --parallel
    if ($LASTEXITCODE -ne 0) {
        throw "CMake build ($PgoMode, $BuildTarget) failed with exit code $LASTEXITCODE"
    }
}

$llvmProfdata = Resolve-LlvmProfdata -ClangClPath $ClangCl

if ($Mode -eq "Merge") {
    $rawFiles = @(Get-ChildItem -Path $ProfRawDir -Filter "*.profraw" -File -ErrorAction SilentlyContinue)
    if ($rawFiles.Count -eq 0) {
        throw "No .profraw files found in $ProfRawDir"
    }
    $outParent = Split-Path -Parent $ProfDataPath
    if ($outParent -and -not (Test-Path $outParent)) {
        New-Item -ItemType Directory -Path $outParent -Force | Out-Null
    }
    $rawPaths = @($rawFiles | ForEach-Object { $_.FullName })
    Write-Host "[PGO] Merging $($rawFiles.Count) .profraw file(s) -> $ProfDataPath ..."
    & $llvmProfdata merge -sparse -o $ProfDataPath @rawPaths
    if ($LASTEXITCODE -ne 0) {
        throw "llvm-profdata merge failed with exit code $LASTEXITCODE"
    }
    $info = Assert-PgoProfdataCompatible -LlvmProfdata $llvmProfdata -Path $ProfDataPath
    Write-Host "[PGO] Merged profile OK: functions=$($info.Functions) bytes=$($info.Bytes) sha256=$($info.Sha256)"
    exit 0
}

Import-VcvarsEnvironment -BatPath $VcvarsPath

if ($Mode -eq "Generate") {
    $genDir = if ($BuildDir) { $BuildDir } else { "D:/Games/KytyPS5/_Build/windows/pgo-gen" }
    Invoke-PgoConfigureAndBuild -PgoMode "GENERATE" -OutBuildDir $genDir -ProfilePath "" -BuildTarget $Target
    if (-not (Test-Path $ProfRawDir)) {
        New-Item -ItemType Directory -Path $ProfRawDir -Force | Out-Null
    }
    Write-Host "[PGO] Instrumented build ready in $genDir"
    Write-Host "[PGO] Run training with: `$env:LLVM_PROFILE_FILE = `"$ProfRawDir/kyty-%p-%m.profraw`""
    exit 0
}

if ($Mode -eq "Use") {
    $useDir = if ($BuildDir) { $BuildDir } else { "D:/Games/KytyPS5/_Build/windows/pgo-use" }
    $before = Assert-PgoProfdataCompatible -LlvmProfdata $llvmProfdata -Path $ProfDataPath
    Write-Host "[PGO] Profile verified before build: functions=$($before.Functions) sha256=$($before.Sha256)"
    Invoke-PgoConfigureAndBuild -PgoMode "USE" -OutBuildDir $useDir -ProfilePath $ProfDataPath -BuildTarget $Target
    $afterHash = (Get-FileHash -Algorithm SHA256 -Path $ProfDataPath).Hash
    if ($afterHash -ne $before.Sha256) {
        throw "PGO profile SHA-256 changed during build ($($before.Sha256) -> $afterHash)"
    }
    Write-Host "[PGO] PGO-USE build complete in $useDir (profile SHA-256 verified unchanged)"
    exit 0
}

if ($Mode -eq "Verify") {
    $smokeTarget = if ($Target -and $Target -ne "kyty_emulator") { $Target } else { "trophy_system_tests" }
    $smokeRoot = "D:/Games/KytyPS5/_Build/windows/pgo-smoke"
    $smokeGen = "$smokeRoot/gen"
    $smokeUse = "$smokeRoot/use"
    $smokeRaw = "$smokeRoot/raw"
    $smokeData = "$smokeRoot/smoke.profdata"

    if (Test-Path $smokeRoot) {
        Remove-Item -Path $smokeRoot -Recurse -Force
    }
    New-Item -ItemType Directory -Path $smokeRaw -Force | Out-Null

    try {
        Invoke-PgoConfigureAndBuild -PgoMode "GENERATE" -OutBuildDir $smokeGen -ProfilePath "" -BuildTarget $smokeTarget

        $genExe = Join-Path $smokeGen "$smokeTarget.exe"
        if (-not (Test-Path $genExe)) {
            throw "Expected generated executable not found: $genExe"
        }
        $prevProfEnv = $env:LLVM_PROFILE_FILE
        try {
            $env:LLVM_PROFILE_FILE = (Join-Path $smokeRaw "smoke-%p-%m.profraw")
            Write-Host "[PGO] Running instrumented $smokeTarget.exe ..."
            & $genExe
            if ($LASTEXITCODE -ne 0) {
                throw "Instrumented $smokeTarget.exe failed with exit code $LASTEXITCODE"
            }
        } finally {
            $env:LLVM_PROFILE_FILE = $prevProfEnv
        }

        $rawFiles = @(Get-ChildItem -Path $smokeRaw -Filter "*.profraw" -File)
        if ($rawFiles.Count -eq 0) {
            throw "Instrumented $smokeTarget.exe did not emit any .profraw files in $smokeRaw"
        }
        $rawPaths = @($rawFiles | ForEach-Object { $_.FullName })
        & $llvmProfdata merge -sparse -o $smokeData @rawPaths
        if ($LASTEXITCODE -ne 0) {
            throw "llvm-profdata merge failed with exit code $LASTEXITCODE"
        }
        $before = Assert-PgoProfdataCompatible -LlvmProfdata $llvmProfdata -Path $smokeData
        Write-Host "[PGO] Smoke profdata verified: functions=$($before.Functions) bytes=$($before.Bytes) sha256=$($before.Sha256)"

        Invoke-PgoConfigureAndBuild -PgoMode "USE" -OutBuildDir $smokeUse -ProfilePath $smokeData -BuildTarget $smokeTarget
        $afterHash = (Get-FileHash -Algorithm SHA256 -Path $smokeData).Hash
        if ($afterHash -ne $before.Sha256) {
            throw "Smoke profdata SHA-256 changed during USE build"
        }

        $useExe = Join-Path $smokeUse "$smokeTarget.exe"
        Write-Host "[PGO] Running PGO-optimized $smokeTarget.exe ..."
        & $useExe
        if ($LASTEXITCODE -ne 0) {
            throw "PGO-optimized $smokeTarget.exe failed with exit code $LASTEXITCODE"
        }
        Write-Host "[PGO] End-to-end Windows clang-cl PGO verification PASSED ($smokeTarget)"
    } finally {
        if (Test-Path $smokeRoot) {
            Remove-Item -Path $smokeRoot -Recurse -Force
        }
    }
    exit 0
}
