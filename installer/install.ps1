# Installs lumi and lumid on Windows (x86-64, ARM64).
#
#   irm https://lumi.lumilio.org/install.ps1 | iex
#
# $env:LUMI_VERSION      a release tag such as v0.1.0 (default: the latest)
# $env:LUMI_INSTALL_DIR  where the binaries go (default: ~\.lumi\bin)
# $env:LUMI_NO_MODIFY_PATH = "1" leaves the user PATH alone

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$base = if ($env:LUMI_DOWNLOAD_BASE) { $env:LUMI_DOWNLOAD_BASE } else { "https://lumi.lumilio.org" }
$dir = if ($env:LUMI_INSTALL_DIR) { $env:LUMI_INSTALL_DIR } else { Join-Path $HOME ".lumi\bin" }

$arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
switch ("$arch") {
    "X64" { $cpu = "x86_64" }
    "Arm64" { $cpu = "aarch64" }
    default { throw "lumi install: unsupported CPU $arch" }
}
$target = "$cpu-pc-windows-msvc"

$version = $env:LUMI_VERSION
if (-not $version) {
    $version = (Invoke-RestMethod -UseBasicParsing "$base/latest").Trim()
}
$asset = "lumi-$target.zip"
Write-Host "Installing lumi $version for $target"

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("lumi-" + [System.Guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $zip = Join-Path $tmp $asset
    Invoke-WebRequest -UseBasicParsing "$base/download/$version/$asset" -OutFile $zip
    $sum = Invoke-WebRequest -UseBasicParsing "$base/download/$version/$asset.sha256"
    $text = if ($sum.Content -is [byte[]]) { [System.Text.Encoding]::UTF8.GetString($sum.Content) } else { "$($sum.Content)" }
    $expected = $text.Trim().Split(" ")[0].ToLowerInvariant()
    $actual = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLowerInvariant()
    if ($expected -ne $actual) { throw "lumi install: checksum mismatch for $asset" }

    Expand-Archive -Path $zip -DestinationPath $tmp -Force
    if (Get-Process -Name lumid -ErrorAction SilentlyContinue) {
        throw "lumi install: lumid is running; run ``lumi stop`` first, then install again"
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($bin in "lumi.exe", "lumid.exe") {
        Copy-Item -Force (Join-Path $tmp "lumi-$target\$bin") (Join-Path $dir $bin)
    }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
Write-Host "Installed lumi and lumid to $dir"

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$entries = @($userPath -split ";" | Where-Object { $_ })
if ($entries -notcontains $dir -and $env:LUMI_NO_MODIFY_PATH -ne "1") {
    [Environment]::SetEnvironmentVariable("Path", (($entries + $dir) -join ";"), "User")
    $env:Path = "$env:Path;$dir"
    Write-Host "Added $dir to your user PATH; open a new terminal to use it"
}

if (-not (Test-Path (Join-Path $env:SystemRoot "System32\vcruntime140.dll"))) {
    Write-Host ""
    Write-Host "lumi needs the Microsoft Visual C++ Redistributable:"
    Write-Host "  https://aka.ms/vs/17/release/vc_redist.$(if ($cpu -eq 'aarch64') { 'arm64' } else { 'x64' }).exe"
}
Write-Host ""
Write-Host "Run ``lumi`` to choose capabilities and start the node."
