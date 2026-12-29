# analizar_ast.ps1 -- resumen plano del AST de un comando de PowerShell (docs/76, pieza piezas/efectos.hpp).
#
# SOLO ANALIZA (Parser::ParseInput): jamas ejecuta lo que recibe. El comando llega por la entrada estandar,
# nunca por la linea de ordenes.
#   sin -Lote : toda la entrada es UN comando (UTF-8). Salida: las lineas del resumen y una linea "."
#   con -Lote : cada linea de entrada es un comando en base64 (UTF-8). Por cada una: su resumen y una linea "."
#               (la salida se vacia cada vez, asi que sirve como proceso que se queda abierto)
#
# Formato: una linea por nodo, campos separados por tabulador; en los textos \\ \t \r \n van escapados.
#   E  mensaje                                    error de analisis
#   X  motivo                                     construccion que no se analiza (using, configuration, switch -File...)
#   F  nombre desplazamiento arriba               funcion definida en el texto (arriba=1: sentencia de primer nivel)
#   C  cid pid pos len op nclase nombre resuelto desplazamiento
#                                                 comando: tuberia pid, posicion pos de len; op: - & . ;
#                                                 nclase: lit blk dyn ; resuelto: en minusculas y con el alias de fabrica deshecho
#   P  cid nombre pegado                          parametro (pegado=1: -Nombre:valor; el valor es el A siguiente)
#   A  cid clase texto                            argumento; clase: lit exp var item itemn spl blk hash sub
#                                                 ("+clase" = otro elemento de la misma lista a,b,c)
#   R  cid anexa clase texto                      redireccion a archivo (cid 0: sobre una expresion)
#   Q  pid pos len clase                          elemento de tuberia que no es un comando (const / otro)
#   M  estatico receptor tipo miembro nargs [clase texto] x3
#                                                 llamada a un miembro; receptor: tipo cad var otro
#   S  tipo miembro asignado                      propiedad estatica ("-": propiedad de instancia asignada)
#   T  tipo                                       conversion [tipo]expresion
#   V  unidad nombre asignado                     variable con unidad ($env:X, ${C:\ruta})
param([switch]$Lote)
$ErrorActionPreference = 'Stop'
$utf8 = New-Object System.Text.UTF8Encoding($false)
$entrada = New-Object System.IO.StreamReader([Console]::OpenStandardInput(), $utf8)
$salida = New-Object System.IO.StreamWriter([Console]::OpenStandardOutput(), $utf8)
$salida.NewLine = "`n"

# alias de fabrica de Windows PowerShell 5.1 (sesion sin perfil): tabla fija, no depende del estado de la sesion
$script:ALIAS = @{}
foreach ($par in @(
'%=ForEach-Object'
'?=Where-Object'
'ac=Add-Content'
'asnp=Add-PSSnapIn'
'cat=Get-Content'
'cd=Set-Location'
'CFS=ConvertFrom-String'
'chdir=Set-Location'
'clc=Clear-Content'
'clear=Clear-Host'
'clhy=Clear-History'
'cli=Clear-Item'
'clp=Clear-ItemProperty'
'cls=Clear-Host'
'clv=Clear-Variable'
'cnsn=Connect-PSSession'
'compare=Compare-Object'
'copy=Copy-Item'
'cp=Copy-Item'
'cpi=Copy-Item'
'cpp=Copy-ItemProperty'
'curl=Invoke-WebRequest'
'cvpa=Convert-Path'
'dbp=Disable-PSBreakpoint'
'del=Remove-Item'
'diff=Compare-Object'
'dir=Get-ChildItem'
'dnsn=Disconnect-PSSession'
'ebp=Enable-PSBreakpoint'
'echo=Write-Output'
'epal=Export-Alias'
'epcsv=Export-Csv'
'epsn=Export-PSSession'
'erase=Remove-Item'
'etsn=Enter-PSSession'
'exsn=Exit-PSSession'
'fc=Format-Custom'
'fhx=Format-Hex'
'fl=Format-List'
'foreach=ForEach-Object'
'ft=Format-Table'
'fw=Format-Wide'
'gal=Get-Alias'
'gbp=Get-PSBreakpoint'
'gc=Get-Content'
'gcai=Get-CimAssociatedInstance'
'gcb=Get-Clipboard'
'gci=Get-ChildItem'
'gcim=Get-CimInstance'
'gcls=Get-CimClass'
'gcm=Get-Command'
'gcms=Get-CimSession'
'gcs=Get-PSCallStack'
'gdr=Get-PSDrive'
'ghy=Get-History'
'gi=Get-Item'
'gin=Get-ComputerInfo'
'gjb=Get-Job'
'gl=Get-Location'
'gm=Get-Member'
'gmo=Get-Module'
'gp=Get-ItemProperty'
'gps=Get-Process'
'gpv=Get-ItemPropertyValue'
'group=Group-Object'
'gsn=Get-PSSession'
'gsnp=Get-PSSnapIn'
'gsv=Get-Service'
'gtz=Get-TimeZone'
'gu=Get-Unique'
'gv=Get-Variable'
'gwmi=Get-WmiObject'
'h=Get-History'
'history=Get-History'
'icim=Invoke-CimMethod'
'icm=Invoke-Command'
'iex=Invoke-Expression'
'ihy=Invoke-History'
'ii=Invoke-Item'
'ipal=Import-Alias'
'ipcsv=Import-Csv'
'ipmo=Import-Module'
'ipsn=Import-PSSession'
'irm=Invoke-RestMethod'
'ise=powershell_ise.exe'
'iwmi=Invoke-WMIMethod'
'iwr=Invoke-WebRequest'
'kill=Stop-Process'
'lp=Out-Printer'
'ls=Get-ChildItem'
'man=help'
'md=mkdir'
'measure=Measure-Object'
'mi=Move-Item'
'mount=New-PSDrive'
'move=Move-Item'
'mp=Move-ItemProperty'
'mv=Move-Item'
'nal=New-Alias'
'ncim=New-CimInstance'
'ncms=New-CimSession'
'ncso=New-CimSessionOption'
'ndr=New-PSDrive'
'ni=New-Item'
'nmo=New-Module'
'npssc=New-PSSessionConfigurationFile'
'nsn=New-PSSession'
'nv=New-Variable'
'ogv=Out-GridView'
'oh=Out-Host'
'popd=Pop-Location'
'ps=Get-Process'
'pushd=Push-Location'
'pwd=Get-Location'
'r=Invoke-History'
'rbp=Remove-PSBreakpoint'
'rcie=Register-CimIndicationEvent'
'rcim=Remove-cimInstance'
'rcjb=Receive-Job'
'rcms=Remove-cimSession'
'rcsn=Receive-PSSession'
'rd=Remove-Item'
'rdr=Remove-PSDrive'
'ren=Rename-Item'
'ri=Remove-Item'
'rjb=Remove-Job'
'rm=Remove-Item'
'rmdir=Remove-Item'
'rmo=Remove-Module'
'rni=Rename-Item'
'rnp=Rename-ItemProperty'
'rp=Remove-ItemProperty'
'rsn=Remove-PSSession'
'rsnp=Remove-PSSnapin'
'rujb=Resume-Job'
'rv=Remove-Variable'
'rvpa=Resolve-Path'
'rwmi=Remove-WMIObject'
'sajb=Start-Job'
'sal=Set-Alias'
'saps=Start-Process'
'sasv=Start-Service'
'sbp=Set-PSBreakpoint'
'sc=Set-Content'
'scb=Set-Clipboard'
'scim=Set-CimInstance'
'select=Select-Object'
'set=Set-Variable'
'shcm=Show-Command'
'si=Set-Item'
'sl=Set-Location'
'sleep=Start-Sleep'
'sls=Select-String'
'sort=Sort-Object'
'sp=Set-ItemProperty'
'spjb=Stop-Job'
'spps=Stop-Process'
'spsv=Stop-Service'
'start=Start-Process'
'stz=Set-TimeZone'
'sujb=Suspend-Job'
'sv=Set-Variable'
'swmi=Set-WMIInstance'
'tee=Tee-Object'
'trcm=Trace-Command'
'type=Get-Content'
'wget=Invoke-WebRequest'
'where=Where-Object'
'wjb=Wait-Job'
'write=Write-Output'
)) { $i = $par.IndexOf('=', 1); $script:ALIAS[$par.Substring(0, $i)] = $par.Substring($i + 1) }

function Esc([string]$s) {
    if ($null -eq $s) { return '' }
    return $s.Replace('\', '\\').Replace("`t", '\t').Replace("`r", '\r').Replace("`n", '\n')
}
function EsItemVar($v) {
    $u = $v.VariablePath.UserPath
    return ($u -eq '_' -or $u -eq 'PSItem')
}
# el comando cuyo bloque literal contiene a $_ (0 si $_ puede ser otra cosa: switch, catch, trap, funcion, metodo)
function CmdItem($v) {
    if ($script:anulado) { return 0 }
    $p = $v.Parent
    while ($null -ne $p) {
        $n = $p.GetType().Name
        if ($n -eq 'ScriptBlockExpressionAst') {
            $q = $p.Parent
            if ($null -ne $q -and $q.GetType().Name -eq 'CommandParameterAst') { $q = $q.Parent }
            if ($null -ne $q -and $q.GetType().Name -eq 'CommandAst' -and $script:cid.ContainsKey($q)) { return $script:cid[$q] }
            return 0
        }
        if ($n -eq 'SwitchStatementAst' -or $n -eq 'CatchClauseAst' -or $n -eq 'TrapStatementAst' -or $n -eq 'FunctionDefinitionAst' -or $n -eq 'FunctionMemberAst' -or $n -eq 'InvokeMemberExpressionAst') { return 0 }
        $p = $p.Parent
    }
    return 0
}
function ClaseDe($e) {
    $te = $e.GetType().Name
    if ($te -eq 'StringConstantExpressionAst') { return @('lit', [string]$e.Value) }
    if ($te -eq 'ExpandableStringExpressionAst') { return @('exp', [string]$e.Value) }
    if ($te -eq 'ConstantExpressionAst') { return @('lit', [string]$e.Extent.Text) }
    if ($te -eq 'VariableExpressionAst') {
        if ($e.Splatted) { return @('spl', [string]$e.VariablePath.UserPath) }
        if (EsItemVar $e) { $k = CmdItem $e; if ($k -gt 0) { return @('itemn', "$k") } }
        return @('var', [string]$e.VariablePath.UserPath)
    }
    if ($te -eq 'MemberExpressionAst') {
        $x = $e.Expression
        if (-not $e.Static -and $x.GetType().Name -eq 'VariableExpressionAst' -and (EsItemVar $x) -and $e.Member.GetType().Name -eq 'StringConstantExpressionAst') {
            $mi = [string]$e.Member.Value
            if ($mi -eq 'FullName' -or $mi -eq 'PSPath') { $k = CmdItem $x; if ($k -gt 0) { return @('item', "$k") } }
            if ($mi -eq 'Name') { $k = CmdItem $x; if ($k -gt 0) { return @('itemn', "$k") } }
        }
        return @('sub', '')
    }
    if ($te -eq 'ScriptBlockExpressionAst') { return @('blk', '') }
    if ($te -eq 'HashtableAst') { return @('hash', '') }
    return @('sub', '')
}
function EmitArg([int]$c, $e) {
    if ($e.GetType().Name -eq 'ArrayLiteralAst') {
        $pri = $true
        foreach ($q in $e.Elements) {
            $r = ClaseDe $q
            $pre = '+'; if ($pri) { $pre = '' }
            $script:lin.Add("A`t$c`t$pre" + $r[0] + "`t" + (Esc $r[1]))
            $pri = $false
        }
    } else {
        $r = ClaseDe $e
        $script:lin.Add("A`t$c`t" + $r[0] + "`t" + (Esc $r[1]))
    }
}

function Resumir([string]$texto) {
    $script:lin = New-Object System.Collections.Generic.List[string]
    $tok = $null; $err = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseInput($texto, [ref]$tok, [ref]$err)
    if ($null -ne $err -and $err.Count -gt 0) {
        $k = 0
        foreach ($e in $err) { if ($k -lt 3) { $script:lin.Add("E`t" + (Esc $e.Message)) }; $k++ }
    }
    if ($null -ne $ast.ScriptRequirements) { $script:lin.Add("X`trequires") }
    $nodos = @($ast.FindAll({ $true }, $true))
    $script:cid = @{}; $script:anulado = $false
    $pids = @{}; $izq = @{}; $nc = 0; $np = 0
    foreach ($n in $nodos) {
        $t = $n.GetType().Name
        if ($t -eq 'CommandAst') { $nc++; $script:cid[$n] = $nc }
        elseif ($t -eq 'PipelineAst') { $np++; $pids[$n] = $np }
        elseif ($t -eq 'AssignmentStatementAst') {
            $pend = New-Object System.Collections.Stack
            $pend.Push($n.Left)
            while ($pend.Count -gt 0) {
                $l = $pend.Pop(); $tl = $l.GetType().Name
                if ($tl -eq 'ConvertExpressionAst' -or $tl -eq 'AttributedExpressionAst') { $pend.Push($l.Child) }
                elseif ($tl -eq 'ArrayLiteralAst') { foreach ($q in $l.Elements) { $pend.Push($q) } }
                elseif ($tl -eq 'VariableExpressionAst') { $izq[$l] = $true; if (EsItemVar $l) { $script:anulado = $true } }
                elseif ($tl -eq 'MemberExpressionAst') { $izq[$l] = $true }
            }
        }
        elseif ($t -eq 'ForEachStatementAst') { if (EsItemVar $n.Variable) { $script:anulado = $true } }
    }
    foreach ($n in $nodos) {
        $t = $n.GetType().Name
        if ($t -eq 'PipelineAst') {
            $els = $n.PipelineElements; $len = $els.Count
            for ($i = 0; $i -lt $len; $i++) {
                $el = $els[$i]; $tel = $el.GetType().Name
                if ($tel -ne 'CommandAst') {
                    $cl = 'otro'
                    if ($tel -eq 'CommandExpressionAst') {
                        $tx = $el.Expression.GetType().Name
                        if ($tx -eq 'StringConstantExpressionAst' -or $tx -eq 'ConstantExpressionAst') { $cl = 'const' }
                    }
                    $script:lin.Add("Q`t" + $pids[$n] + "`t$i`t$len`t$cl")
                }
            }
        }
        elseif ($t -eq 'CommandAst') {
            $c = $script:cid[$n]
            $par = $n.Parent; $pp = 0; $pos = 0; $len = 1
            if ($null -ne $par -and $par.GetType().Name -eq 'PipelineAst') { $pp = $pids[$par]; $len = $par.PipelineElements.Count; $pos = $par.PipelineElements.IndexOf($n) }
            $els = $n.CommandElements
            $op = '-'
            $io = [string]$n.InvocationOperator
            if ($io -eq 'Ampersand') { $op = '&' } elseif ($io -eq 'Dot') { $op = '.' }
            $e0 = $els[0]; $t0 = $e0.GetType().Name
            $ncl = 'dyn'; $nom = [string]$e0.Extent.Text; $res = '?'
            if ($t0 -eq 'StringConstantExpressionAst') {
                $ncl = 'lit'; $nom = [string]$e0.Value
                if ($script:ALIAS.ContainsKey($nom)) { $res = $script:ALIAS[$nom].ToLowerInvariant() } else { $res = $nom.ToLowerInvariant() }
            } elseif ($t0 -eq 'ScriptBlockExpressionAst') { $ncl = 'blk'; $nom = ''; $res = '' }
            $script:lin.Add("C`t$c`t$pp`t$pos`t$len`t$op`t$ncl`t" + (Esc $nom) + "`t" + (Esc $res) + "`t" + $n.Extent.StartOffset)
            for ($i = 1; $i -lt $els.Count; $i++) {
                $e = $els[$i]
                if ($e.GetType().Name -eq 'CommandParameterAst') {
                    $peg = 0; if ($null -ne $e.Argument) { $peg = 1 }
                    $script:lin.Add("P`t$c`t" + (Esc $e.ParameterName) + "`t$peg")
                    if ($null -ne $e.Argument) { EmitArg $c $e.Argument }
                } else { EmitArg $c $e }
            }
        }
        elseif ($t -eq 'FileRedirectionAst') {
            $c = 0
            if ($null -ne $n.Parent -and $script:cid.ContainsKey($n.Parent)) { $c = $script:cid[$n.Parent] }
            $ax = 0; if ($n.Append) { $ax = 1 }
            $r = ClaseDe $n.Location
            $script:lin.Add("R`t$c`t$ax`t" + $r[0] + "`t" + (Esc $r[1]))
        }
        elseif ($t -eq 'InvokeMemberExpressionAst') {
            $x = $n.Expression; $tx = $x.GetType().Name
            $est = 0; if ($n.Static) { $est = 1 }
            $rc = 'otro'; $tipo = '-'
            if ($tx -eq 'TypeExpressionAst') { $rc = 'tipo'; $tipo = [string]$x.TypeName.FullName }
            elseif ($tx -eq 'StringConstantExpressionAst' -or $tx -eq 'ExpandableStringExpressionAst') { $rc = 'cad' }
            elseif ($tx -eq 'VariableExpressionAst') { $rc = 'var' }
            $mi = '?'; if ($n.Member.GetType().Name -eq 'StringConstantExpressionAst') { $mi = [string]$n.Member.Value }
            $na = 0; if ($null -ne $n.Arguments) { $na = $n.Arguments.Count }
            $l = "M`t$est`t$rc`t" + (Esc $tipo) + "`t" + (Esc $mi) + "`t$na"
            for ($i = 0; $i -lt 3 -and $i -lt $na; $i++) { $r = ClaseDe $n.Arguments[$i]; $l += "`t" + $r[0] + "`t" + (Esc $r[1]) }
            $script:lin.Add($l)
        }
        elseif ($t -eq 'BaseCtorInvokeMemberExpressionAst') { $script:lin.Add("X`tconstructor de la clase base") }
        elseif ($t -eq 'MemberExpressionAst') {
            $asig = 0; if ($izq.ContainsKey($n)) { $asig = 1 }
            $mi = '?'; if ($n.Member.GetType().Name -eq 'StringConstantExpressionAst') { $mi = [string]$n.Member.Value }
            if ($n.Static) {
                $tipo = '?'
                if ($n.Expression.GetType().Name -eq 'TypeExpressionAst') { $tipo = [string]$n.Expression.TypeName.FullName }
                $script:lin.Add("S`t" + (Esc $tipo) + "`t" + (Esc $mi) + "`t$asig")
            } elseif ($asig -eq 1) { $script:lin.Add("S`t-`t" + (Esc $mi) + "`t1") }
            elseif ($mi -eq '?' -or $mi -ieq 'ScriptBlock') { $script:lin.Add("X`tpropiedad ScriptBlock o de nombre calculado") }
        }
        elseif ($t -eq 'ConvertExpressionAst') { $script:lin.Add("T`t" + (Esc ([string]$n.Type.TypeName.FullName))) }
        elseif ($t -eq 'VariableExpressionAst') {
            $u = [string]$n.VariablePath.UserPath
            $base = $u; $i = $u.LastIndexOf(':'); if ($i -ge 0) { $base = $u.Substring($i + 1) }
            if ($base -ieq 'PSDefaultParameterValues') { $script:lin.Add("X`tPSDefaultParameterValues") }
            if ($n.VariablePath.IsDriveQualified) {
                $j = $u.IndexOf(':')
                $asig = 0; if ($izq.ContainsKey($n)) { $asig = 1 }
                $script:lin.Add("V`t" + (Esc $u.Substring(0, $j)) + "`t" + (Esc $u.Substring($j + 1)) + "`t$asig")
            }
        }
        elseif ($t -eq 'FunctionDefinitionAst') {
            $top = 0
            if ($null -ne $n.Parent -and $n.Parent.GetType().Name -eq 'NamedBlockAst' -and [object]::ReferenceEquals($n.Parent.Parent, $ast)) { $top = 1 }
            $script:lin.Add("F`t" + (Esc $n.Name) + "`t" + $n.Extent.StartOffset + "`t$top")
            if ($n.IsWorkflow) { $script:lin.Add("X`tworkflow") }
        }
        elseif ($t -eq 'UsingStatementAst') { $script:lin.Add("X`tusing") }
        elseif ($t -eq 'DynamicKeywordStatementAst' -or $t -eq 'ConfigurationDefinitionAst') { $script:lin.Add("X`tconfiguration") }
        elseif ($t -eq 'SwitchStatementAst') { if ((([int]$n.Flags) -band 1) -ne 0) { $script:lin.Add("X`tswitch -File") } }
    }
    return $script:lin
}

function Responder([string]$texto) {
    try { $r = @(Resumir $texto) } catch { $r = @("E`t" + (Esc $_.Exception.Message)) }
    foreach ($x in $r) { $salida.WriteLine($x) }
    $salida.WriteLine('.')
    $salida.Flush()
}

if ($Lote) {
    while ($true) {
        $l = $entrada.ReadLine()
        if ($null -eq $l) { break }
        if ($l.Length -eq 0) { continue }
        $t = $null
        try { $t = $utf8.GetString([Convert]::FromBase64String($l)) } catch { $t = $null }
        if ($null -eq $t) { $salida.WriteLine("E`tbase64"); $salida.WriteLine('.'); $salida.Flush(); continue }
        Responder $t
    }
} else {
    Responder ($entrada.ReadToEnd())
}
