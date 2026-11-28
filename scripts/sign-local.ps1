<#
.SYNOPSIS
    Locally signs target\release\screenshot-organizer.exe using a self-signed Windows code-signing certificate.
.DESCRIPTION
    Creates (or reuses) a local self-signed CodeSigningCert in Cert:\CurrentUser\My, exports its public .cer
    so you can optionally trust it on your own machine, and signs the release binary via Windows SDK signtool.exe.
#>
param(
    [string]$BinaryPath = "target\release\screenshot-organizer.exe",
    [string]$Subject = "CN=Screenshot Organizer Local",
    [switch]$TrustLocally
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $BinaryPath)) {
    Write-Error "Binary not found at '$BinaryPath'. Run 'cargo build --release' first."
}

$signtool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName

if (-not $signtool) {
    Write-Error "signtool.exe not found. Install the Windows 10/11 SDK (Signing Tools) via Visual Studio Installer."
}

$cert = Get-ChildItem Cert:\CurrentUser\My |
    Where-Object { $_.Subject -eq $Subject -and $_.EnhancedKeyUsageList.FriendlyName -contains "Code Signing" } |
    Select-Object -First 1

if (-not $cert) {
    Write-Host "Creating self-signed code-signing certificate ($Subject)..."
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject $Subject `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -NotAfter (Get-Date).AddYears(3)
}

if ($TrustLocally) {
    $cerPath = Join-Path $env:TEMP "screenshot-organizer-local.cer"
    Export-Certificate -Cert $cert -FilePath $cerPath | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\CurrentUser\Root" | Out-Null
    Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\CurrentUser\TrustedPublisher" | Out-Null
    Remove-Item $cerPath -Force
    Write-Host "Imported certificate into CurrentUser\Root and CurrentUser\TrustedPublisher."
}

& $signtool sign /sha1 $cert.Thumbprint /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 $BinaryPath
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Timestamp server unreachable; signing without RFC 3161 timestamp..."
    & $signtool sign /sha1 $cert.Thumbprint /fd SHA256 $BinaryPath
}

& $signtool verify /pa $BinaryPath
