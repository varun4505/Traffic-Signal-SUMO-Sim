param(
    [string]$OutputDir = "."
)

$netFile = Join-Path $OutputDir "rich_intersection.net.xml"
$tripFile = Join-Path $OutputDir "rich_intersection.trips.xml"
$rouFile = Join-Path $OutputDir "rich_intersection.rou.xml"
$cfgFile = Join-Path $OutputDir "rich_intersection.sumocfg"

if (-not $env:SUMO_HOME) {
    throw "SUMO_HOME is not set. Set SUMO_HOME before running this script."
}

$randomTrips = Join-Path $env:SUMO_HOME "tools\randomTrips.py"
if (-not (Test-Path $randomTrips)) {
    throw "randomTrips.py not found at $randomTrips"
}

# 3x3 grid gives a denser and more realistic urban flow with turning opportunities.
netgenerate --grid --grid.number=3 --default.lanenumber=2 --tls.guess --output-file $netFile

python $randomTrips -n $netFile -o $tripFile -r $rouFile -b 0 -e 5400 -p 0.8 --fringe-factor 10

@"
<?xml version='1.0' encoding='UTF-8'?>
<configuration xmlns:xsi='http://www.w3.org/2001/XMLSchema-instance' xsi:noNamespaceSchemaLocation='http://sumo.dlr.de/xsd/sumoConfiguration.xsd'>
    <input>
        <net-file value='rich_intersection.net.xml'/>
        <route-files value='rich_intersection.rou.xml'/>
    </input>
    <time>
        <begin value='0'/>
        <end value='5400'/>
        <step-length value='1'/>
    </time>
    <processing>
        <ignore-route-errors value='true'/>
    </processing>
</configuration>
"@ | Set-Content -Path $cfgFile -Encoding UTF8

Write-Host "Richer SUMO assets generated in $OutputDir"
