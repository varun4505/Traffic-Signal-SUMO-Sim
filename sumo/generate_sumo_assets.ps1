param(
    [string]$OutputDir = "."
)

# Generate a 4-way intersection network and random trips using SUMO tools.
$netFile = Join-Path $OutputDir "intersection.net.xml"
$rouFile = Join-Path $OutputDir "intersection.rou.xml"
$cfgFile = Join-Path $OutputDir "intersection.sumocfg"

netgenerate --grid --grid.number=2 --tls.guess --default.lanenumber=1 --output-file $netFile
python "$env:SUMO_HOME\tools\randomTrips.py" -n $netFile -o "$OutputDir\trips.trips.xml" -r $rouFile -b 0 -e 3600 -p 1.8

@"
<?xml version='1.0' encoding='UTF-8'?>
<configuration xmlns:xsi='http://www.w3.org/2001/XMLSchema-instance' xsi:noNamespaceSchemaLocation='http://sumo.dlr.de/xsd/sumoConfiguration.xsd'>
    <input>
        <net-file value='intersection.net.xml'/>
        <route-files value='intersection.rou.xml'/>
    </input>
    <time>
        <begin value='0'/>
        <end value='3600'/>
        <step-length value='1'/>
    </time>
</configuration>
"@ | Set-Content -Path $cfgFile -Encoding UTF8

Write-Host "SUMO assets generated in $OutputDir"
