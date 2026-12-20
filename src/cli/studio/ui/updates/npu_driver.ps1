# Read-only. Query Windows Update only for driver offers applicable to this PC.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$devices = @(Get-CimInstance Win32_PnPEntity -Filter "Present=True" | Where-Object {
    $_.PNPClass -eq 'ComputeAccelerator' -or $_.Name -match 'AI Boost|\bNPU\b|Neural Processing Unit|AMD IPU Device'
})
if (!$devices.Count) { Write-Output '[]'; exit 0 }
$installed = Get-CimInstance Win32_PnPSignedDriver
$online = $env:NEXUS_DRIVER_CHECK -eq 'online'
$state = if ($online) { 'online' } else { 'local' }
try {
    $session = New-Object -ComObject Microsoft.Update.Session
    $session.ClientApplicationID = 'Nexus'
    $search = $session.CreateUpdateSearcher()
    $search.Online = $online
    $result = $search.Search("IsInstalled=0 and IsHidden=0 and Type='Driver'")
    if ($result.ResultCode -ne 2) { throw 'Incomplete Windows Update result' }
    $offers = @($result.Updates)
} catch {
    $state = 'unavailable'
    $offers = @()
}
$rows = @(foreach ($device in $devices) {
    $driver = $installed | Where-Object { $_.DeviceID -eq $device.DeviceID } | Select-Object -First 1
    $ids = @($device.HardwareID) + @($device.CompatibleID)
    $versions = @(foreach ($offer in $offers) {
        if (!$offer.DriverHardwareID -or $ids -notcontains $offer.DriverHardwareID) { continue }
        if ($offer.DriverClass -and $offer.DriverClass -ne $device.PNPClass) { continue }
        $version = [regex]::Match($offer.Title,'\b\d+\.\d+\.\d+\.\d+\b').Value
        if (!$version -and $offer.DriverVerDate -and $driver.DriverDate -and $offer.DriverVerDate.Date -lt $driver.DriverDate.Date) { continue }
        [string]$version
    })
    [pscustomobject]@{
        name = [string]$device.Name
        installed = [string]$driver.DriverVersion
        state = $state
        offers = $versions
    }
})
ConvertTo-Json -InputObject $rows -Depth 3 -Compress
