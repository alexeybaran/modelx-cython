param([Parameter(Mandatory = $true)][string]$Build)

$ErrorActionPreference = 'Stop'
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    throw 'Run from an x64 Visual Studio Developer PowerShell.'
}
if (Test-Path -LiteralPath $Build) {
    throw "The output directory already exists: $Build"
}
$Build = (New-Item -ItemType Directory -Path $Build).FullName
$objects = (New-Item -ItemType Directory -Path (Join-Path $Build 'obj')).FullName

function Invoke-Checked([string]$Program) {
    & $Program @args
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

function Read-NativeSmokeOutput([string]$Program, [string[]]$InputLines) {
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = Join-Path $Build "$Program.exe"
    $start.WorkingDirectory = $Build
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    # Windows PowerShell can inherit UTF-8 with a preamble from the runner.
    # The fixture protocol begins with a number and accepts plain ASCII.
    $previousEncoding = [Console]::InputEncoding
    try {
        [Console]::InputEncoding = [Text.Encoding]::ASCII
        $process = [System.Diagnostics.Process]::Start($start)
    } finally {
        [Console]::InputEncoding = $previousEncoding
    }
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        foreach ($line in $InputLines) { $process.StandardInput.WriteLine($line) }
        $process.StandardInput.Close()
        $process.WaitForExit()
        if ($stderr.Result) { Write-Host $stderr.Result.TrimEnd() }
        if ($process.ExitCode -ne 0) {
            throw "$Program exited with code $($process.ExitCode)"
        }
        $stdout.Result -split '\r?\n' | Where-Object { $_ -ne '' }
    } finally {
        $process.Dispose()
    }
}

Push-Location -LiteralPath $objects
try {
    $flags = '/nologo', '/O2', '/W4', '/WX', '/fp:strict', '/MT'
    $cpp = '/std:c++17', '/EHsc', '/openmp'
    Invoke-Checked cl.exe @flags @cpp /c "$PSScriptRoot/mx.cpp"
    Invoke-Checked cl.exe @flags @cpp "$PSScriptRoot/forecast.cpp" mx.obj /Feforecast.exe
    Invoke-Checked link.exe /NOLOGO /DLL /EXPORT:mx_project_v1 /OUT:mxprobe.dll mx.obj
    foreach ($program in 'verify', 'dashboard') {
        Invoke-Checked cl.exe @flags /std:c11 /D_CRT_SECURE_NO_WARNINGS "${PSScriptRoot}/$program.c" mxprobe.lib "/Fe$program.exe"
    }

    $exports = Invoke-Checked dumpbin.exe /NOLOGO /EXPORTS mxprobe.dll
    $exports | Set-Content -Encoding Ascii mxprobe.exports
    $names = $exports | ForEach-Object {
        if ($_ -match '^\s+\d+\s+[\da-f]+\s+[\da-f]+\s+(\S+)') { $Matches[1] }
    }
    if (@($names).Count -ne 1 -or $names -cne 'mx_project_v1') {
        throw "Unexpected DLL exports: $names"
    }
    foreach ($file in 'forecast.exe', 'mxprobe.dll', 'verify.exe', 'dashboard.exe') {
        $imports = Invoke-Checked dumpbin.exe /NOLOGO /IMPORTS $file
        $imports | Set-Content -Encoding Ascii "$file.imports"
        if ($imports -match 'python\d*t?(_d)?\.dll|\b_?Py[A-Z_]') {
            throw "Unexpected Python import in $file"
        }
        $dynamic = $file -in 'verify.exe', 'dashboard.exe'
        if ([bool]($imports -match '^\s+mxprobe\.dll\s*$') -ne $dynamic) {
            throw "Unexpected fixture DLL dependencies in $file"
        }
        Copy-Item -LiteralPath $file -Destination $Build
    }
    $openmp = Join-Path $env:VCToolsRedistDir 'x64/Microsoft.VC143.OpenMP/vcomp140.dll'
    Copy-Item -LiteralPath $openmp -Destination $Build
} finally {
    Pop-Location
}

$pathBefore = $env:Path
$dynamicBefore = $env:OMP_DYNAMIC
Push-Location -LiteralPath $Build
try {
    $env:Path = Join-Path $env:SystemRoot 'System32'
    $env:OMP_DYNAMIC = 'FALSE'
    $reference = @(Read-NativeSmokeOutput verify)
    $rows = @(Read-NativeSmokeOutput forecast @("2 0.01 5", "100 0", "250 1", "100 3", "500 12", "120 120"))
    if ($reference.Count -ne 5 -or $rows.Count -ne 5) {
        throw "Expected five successful CLI results. Oracle returned $($reference.Count) and the CLI returned $($rows.Count)."
    }
    $total = 0.0
    for ($i = 0; $i -lt 5; ++$i) {
        $value = [double]$reference[$i]
        if (-not ([Math]::Abs($value - [double]$rows[$i]) -le 1e-6)) {
            throw "CLI result disagrees with the C oracle at row $i"
        }
        $total += $value
    }
    $events = @(Read-NativeSmokeOutput dashboard @("1 1 -0.01", "3 3 0.01", "3 2 0.02", "4 4 -1"))
    if ($events.Count -ne 4 -or
        $events[0] -cnotmatch '^show 1 ([0-9.]+)$' -or [double]$Matches[1] -le 0 -or
        [double]$Matches[1] -ge $total -or
        $events[1] -cnotmatch '^show 3 ([0-9.]+)$' -or
        [Math]::Abs([double]$Matches[1] - $total) -gt 1e-6 -or
        $events[2] -cne 'stale 2' -or $events[3] -cne 'error 2') {
        throw "Unexpected dashboard events: $events"
    }
    $reference | Set-Content -Encoding Ascii ref
    $rows | Set-Content -Encoding Ascii rows
    $events | Set-Content -Encoding Ascii events
    $events
} finally {
    $env:Path = $pathBefore
    $env:OMP_DYNAMIC = $dynamicBefore
    Pop-Location
}
Write-Output 'Native smoke checks passed'
