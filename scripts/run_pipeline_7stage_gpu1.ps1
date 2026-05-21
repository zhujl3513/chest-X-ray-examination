# ================================================================
# 胸部X线检测 — 7阶段渐进式训练管线 (纯yolo11l, GPU1, ~15h)
#
# 路线: 7class(refine+push) → 14class(transfer→unfreeze→full→refine→polish)
# 策略: backbone从7类充分继承, 逐阶段释放/精修, 每次只改可控变量
# 每阶段: 严格综合早停, 失败自动跳过, 日志全记录
#
# 目标: 肺炎种类识别98% + mAP50-95冲刺50%
# ================================================================

$ErrorActionPreference = "Continue"
$StartTime = Get-Date

# === 路径 ===
$PythonExe = "E:\biyesheji\venv\Scripts\python.exe"
$TrainScript = "E:\biyesheji\train_yolo_detection_v1.py"
$ConfigDir = "E:\biyesheji\configs\train_lines"
$LogDir = "E:\biyesheji"
$LogFile = Join-Path $LogDir "pipeline_7stage_$(Get-Date -Format 'yyyyMMdd_HHmmss')_log.txt"

# === GPU1 环境 ===
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = 'E:\biyesheji\ultralytics'
$env:ULTRALYTICS_NPY_CACHE_DIR = 'E:\biyesheji\datasets\yolo_detection_dataset_v1\npy'

# ================================================================
# 7个Stage定义
#   Name:     stage标识
#   Yaml:     配置文件
#   Depends:  依赖的前置stage (用于失败检查)
#   Dataset:  使用的数据集类别
#   EstMin:   预计耗时(分钟)
#   Desc:     简要说明
# ================================================================
$Stages = @(
    @{Name="s1"; Yaml="pipeline_s1_7class_headonly_896_20260522.yaml";  Depends=@();    Dataset="7class"; EstMin=90;  Desc="7class head-only refine from best"},
    @{Name="s2"; Yaml="pipeline_s2_7class_push_896_20260522.yaml";       Depends=@("s1"); Dataset="7class"; EstMin=120; Desc="7class aggressive push v2"},
    @{Name="s3"; Yaml="pipeline_s3_14class_transfer_896_20260522.yaml";  Depends=@("s2"); Dataset="14class";EstMin=150; Desc="14class backbone transfer from 7class"},
    @{Name="s4"; Yaml="pipeline_s4_14class_unfreeze_896_20260522.yaml";  Depends=@("s3"); Dataset="14class";EstMin=150; Desc="14class partial unfreeze"},
    @{Name="s5"; Yaml="pipeline_s5_14class_full_896_20260522.yaml";      Depends=@("s4"); Dataset="14class";EstMin=150; Desc="14class full training"},
    @{Name="s6"; Yaml="pipeline_s6_14class_refine_896_20260522.yaml";    Depends=@("s5"); Dataset="14class";EstMin=120; Desc="14class refine"},
    @{Name="s7"; Yaml="pipeline_s7_14class_polish_896_20260522.yaml";    Depends=@("s6"); Dataset="14class";EstMin=90;  Desc="14class head-only final polish"}
)

$TotalEstMin = ($Stages | Measure-Object -Property EstMin -Sum).Sum
$TotalEstH = [math]::Round($TotalEstMin / 60, 1)

# ================================================================
# 日志函数
# ================================================================
function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "HH:mm:ss"
    $line = "$ts | $Message"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

function Get-Elapsed {
    $elapsed = (Get-Date) - $script:StartTime
    return "{0:D2}:{1:D2}:{2:D2}" -f $elapsed.Hours, $elapsed.Minutes, $elapsed.Seconds
}

# ================================================================
# Stage执行函数
# ================================================================
function Invoke-TrainingStage {
    param(
        [string]$StageName,
        [string]$YamlFile,
        [string[]]$Depends
    )

    # 检查依赖stage是否通过
    foreach ($dep in $Depends) {
        $depResult = $script:StageResultMap[$dep]
        if ($depResult -ne $true) {
            Write-Log "[$StageName] SKIP: dependency '$dep' failed or not run"
            return $null
        }
    }

    $YamlPath = Join-Path $ConfigDir $YamlFile
    if (-not (Test-Path $YamlPath)) {
        Write-Log "[$StageName] ERROR: YAML not found: $YamlPath"
        return $false
    }

    Write-Log ""
    Write-Log "========================================"
    Write-Log "[$StageName] START | Elapsed: $(Get-Elapsed)"
    Write-Log "[$StageName] YAML: $YamlFile"
    Write-Log "========================================"

    $stageStart = Get-Date
    $proc = Start-Process -FilePath $PythonExe `
        -ArgumentList "-u", $TrainScript, "--config-yaml", $YamlPath `
        -NoNewWindow -Wait -PassThru

    $exitCode = $proc.ExitCode
    $stageElapsed = [math]::Round(((Get-Date) - $stageStart).TotalMinutes, 1)
    $totalElapsed = Get-Elapsed

    if ($exitCode -eq 0) {
        Write-Log "[$StageName] PASS (exit=0, stage=${stageElapsed}min, total=${totalElapsed})"
        return $true
    } else {
        Write-Log "[$StageName] FAIL (exit=$exitCode, stage=${stageElapsed}min, total=${totalElapsed})"
        return $false
    }
}

# ================================================================
# 主流程
# ================================================================
Write-Log "========================================================="
Write-Log "PIPELINE START: 7 stages / pure yolo11l / GPU1"
Write-Log "Estimated: ~$TotalEstH hours"
Write-Log "Log: $LogFile"
Write-Log "========================================================="
Write-Log ""

$Passed = 0
$Failed = 0
$Skipped = 0
$script:StageResultMap = @{}

for ($i = 0; $i -lt $Stages.Count; $i++) {
    $stage = $Stages[$i]
    $stageNum = $i + 1
    $remaining = 0
    for ($j = $i; $j -lt $Stages.Count; $j++) { $remaining += $Stages[$j].EstMin }
    $remainingH = [math]::Round($remaining / 60, 1)

    Write-Log ""
    Write-Log ">>> STAGE $stageNum/7 $($stage.Name) [$($stage.Dataset)] <<<"
    Write-Log "    $($stage.Desc)"
    Write-Log "    Est: $($stage.EstMin)min | Remaining budget: ~${remainingH}h"

    $ok = Invoke-TrainingStage -StageName $stage.Name -YamlFile $stage.Yaml -Depends $stage.Depends

    if ($null -eq $ok) { 
        # dependency skip case
        $script:StageResultMap[$stage.Name] = $false
        $Skipped++
    } elseif ($ok) {
        $script:StageResultMap[$stage.Name] = $true
        $Passed++
    } else {
        $script:StageResultMap[$stage.Name] = $false
        $Failed++
    }
}

# ================================================================
# 总结
# ================================================================
$totalElapsed = Get-Elapsed
Write-Log ""
Write-Log "========================================================="
Write-Log "PIPELINE COMPLETE"
Write-Log "  Passed: $Passed | Failed: $Failed | Skipped: $Skipped"
Write-Log "  Total elapsed: $totalElapsed"
Write-Log "========================================================="
Write-Log ""

Write-Log "=== STAGE RESULTS ==="
foreach ($stage in $Stages) {
    $status = $script:StageResultMap[$stage.Name]
    if ($status -eq $true) { $icon = "[PASS]" }
    elseif ($status -eq $false -and $status -ne $null) { $icon = "[FAIL]" }
    else { $icon = "[SKIP]" }
    Write-Log "  $icon Stage $($stage.Name) - $($stage.Desc)"
}

Write-Log ""
Write-Log "=== FINAL CHECKPOINTS ==="
$checkpoints = @(
    "E:\biyesheji\runs\detect\pipeline_s1_7class_headonly_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s2_7class_push_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s3_14class_transfer_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s4_14class_unfreeze_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s5_14class_full_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s6_14class_refine_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s7_14class_polish_896_20260522_r1\weights\best.pt"
)

foreach ($cp in $checkpoints) {
    $cpName = (Split-Path (Split-Path (Split-Path $cp -Parent) -Parent) -Leaf)
    if (Test-Path $cp) {
        $sizeMB = [math]::Round((Get-Item $cp).Length / 1MB, 1)
        Write-Log "  [OK] $cpName => best.pt ($sizeMB MB)"
    } else {
        Write-Log "  [  ] $cpName => not found"
    }
}

Write-Log ""
Write-Log "=== FINAL MODEL ==="
$finalCP = $checkpoints[-1]
if (Test-Path $finalCP) {
    Write-Log "  BEST: $finalCP"
    # 尝试读取评估结果
    $evalDir = Split-Path (Split-Path $finalCP -Parent) -Parent
    $evalFile = Join-Path $evalDir "evaluation_summary.json"
    if (Test-Path $evalFile) {
        $eval = Get-Content $evalFile -Raw | ConvertFrom-Json
        $test50 = $eval.test.'metrics/mAP50(B)'
        $test5095 = $eval.test.'metrics/mAP50-95(B)'
        Write-Log "  test mAP50: $test50"
        Write-Log "  test mAP50-95: $test5095"
    }
} else {
    Write-Log "  No final checkpoint - pipeline may have failed early"
}

Write-Log ""
Write-Log "Pipeline finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Log "Log saved to: $LogFile"