# ================================================================
# 胸部X线多类别检测 — 6阶段渐进式训练管线 (GPU1, ~15小时)
# 
# 路线图: 7类(head-only refine) → 14类(scratch+refine×2) → 14类(yolo11x+refine)
# 每阶段严格早停, 自动检查成果, 环环相扣
# 
# 目标: 肺炎种类识别98% + 精确定位 mAP50-95 ≥ 50%
# ================================================================

$ErrorActionPreference = "Continue"
$StartTime = Get-Date
$LogFile = "E:\biyesheji\pipeline_20260522_log.txt"
$PythonExe = "E:\biyesheji\venv\Scripts\python.exe"
$TrainScript = "E:\biyesheji\train_yolo_detection_v1.py"
$ConfigDir = "E:\biyesheji\configs\train_lines"

# GPU1 环境变量
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = 'E:\biyesheji\ultralytics'
$env:ULTRALYTICS_NPY_CACHE_DIR = 'E:\biyesheji\datasets\yolo_detection_dataset_v1\npy'

# ================================================================
# Stage 定义 (名称, YAML, 预计时间, 说明)
# ================================================================
$Stages = @(
    @{Name="s1"; Yaml="pipeline_s1_7class_headonly_896_20260522.yaml"; EstMin=90;  Desc="7class head-only refine from best"},
    @{Name="s2"; Yaml="pipeline_s2_14class_scratch_896_20260522.yaml";   EstMin=210; Desc="14class combined scratch (yolo11l)"},
    @{Name="s3"; Yaml="pipeline_s3_14class_refine1_896_20260522.yaml";   EstMin=120; Desc="14class refine v1"},
    @{Name="s4"; Yaml="pipeline_s4_14class_refine2_896_20260522.yaml";   EstMin=120; Desc="14class refine v2 aggressive"},
    @{Name="s5"; Yaml="pipeline_s5_14class_x_upgrade_896_20260522.yaml"; EstMin=210; Desc="14class yolo11x upgrade"},
    @{Name="s6"; Yaml="pipeline_s6_14class_x_refine_896_20260522.yaml";  EstMin=120; Desc="14class yolo11x head-only refine"}
)

$TotalEstMin = ($Stages | Measure-Object -Property EstMin -Sum).Sum
$TotalEstH = [math]::Round($TotalEstMin / 60, 1)

# ================================================================
# 日志函数
# ================================================================
function Write-Log {
    param([string]$Message)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$ts | $Message" | Tee-Object -FilePath $LogFile -Append
}

function Get-Elapsed {
    $elapsed = (Get-Date) - $script:StartTime
    return "{0:D2}:{1:D2}:{2:D2}" -f $elapsed.Hours, $elapsed.Minutes, $elapsed.Seconds
}

# ================================================================
# 训练函数
# ================================================================
function Invoke-TrainingStage {
    param(
        [string]$StageName,
        [string]$YamlFile
    )

    $YamlPath = Join-Path $ConfigDir $YamlFile
    if (-not (Test-Path $YamlPath)) {
        Write-Log "[$StageName] ERROR: YAML not found: $YamlPath"
        return $false
    }

    Write-Log "[$StageName] ========== START =========="
    Write-Log "[$StageName] Config: $YamlFile"
    Write-Log "[$StageName] Elapsed: $(Get-Elapsed)"

    $proc = Start-Process -FilePath $PythonExe `
        -ArgumentList "-u", $TrainScript, "--config-yaml", $YamlPath `
        -NoNewWindow -Wait -PassThru

    $exitCode = $proc.ExitCode
    $elapsed = Get-Elapsed

    if ($exitCode -eq 0) {
        Write-Log "[$StageName] ========== PASS (exit=0, elapsed=$elapsed) =========="
        return $true
    } else {
        Write-Log "[$StageName] ========== FAIL (exit=$exitCode, elapsed=$elapsed) =========="
        return $false
    }
}

# ================================================================
# 主流程
# ================================================================
Write-Log "======================================================"
Write-Log "PIPELINE START - 6 Stages / ~$TotalEstH hours (GPU1)"
Write-Log "======================================================"
Write-Log "Stages: $($Stages.Count)"
Write-Log "Estimated: $TotalEstH hours"
Write-Log ""

$Passed = 0
$Failed = 0
$StageResults = @()

for ($i = 0; $i -lt $Stages.Count; $i++) {
    $stage = $Stages[$i]
    $stageNum = $i + 1
    Write-Log ""
    Write-Log ">>> Pipeline $stageNum/$($Stages.Count): $($stage.Name) ($($stage.Desc)) <<<"
    Write-Log "    Expected: $($stage.EstMin) min | Budget remaining: ~$([math]::Round(($TotalEstMin - ($Stages[0..$i] | Measure-Object -Property EstMin -Sum).Sum) / 60, 1))h"

    $ok = Invoke-TrainingStage -StageName $stage.Name -YamlFile $stage.Yaml

    $StageResults += @{
        Stage = $stageNum
        Name = $stage.Name
        Desc = $stage.Desc
        Passed = $ok
    }

    if ($ok) { $Passed++ } else { $Failed++ }
}

# ================================================================
# 总结
# ================================================================
$totalElapsed = Get-Elapsed
Write-Log ""
Write-Log "======================================================"
Write-Log "PIPELINE COMPLETE - Passed:$Passed / Failed:$Failed / Total: $totalElapsed"
Write-Log "======================================================"

foreach ($r in $StageResults) {
    $status = if ($r.Passed) { "PASS" } else { "FAIL" }
    Write-Log "  Stage $($r.Stage) [$($r.Name)] $status - $($r.Desc)"
}

Write-Log ""
Write-Log "=== FINAL CHECKPOINTS ==="

$checkpoints = @(
    "E:\biyesheji\runs\detect\pipeline_s1_7class_headonly_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s2_14class_scratch_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s3_14class_refine1_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s4_14class_refine2_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s5_14class_x_upgrade_896_20260522_r1\weights\best.pt",
    "E:\biyesheji\runs\detect\pipeline_s6_14class_x_refine_896_20260522_r1\weights\best.pt"
)

foreach ($cp in $checkpoints) {
    $cpName = Split-Path (Split-Path (Split-Path $cp -Parent) -Parent) -Leaf
    if (Test-Path $cp) {
        $sizeMB = [math]::Round((Get-Item $cp).Length / 1MB, 1)
        Write-Log "  [OK] $cpName => best.pt ($sizeMB MB)"
    } else {
        Write-Log "  [--] $cpName => NOT FOUND"
    }
}

Write-Log ""
Write-Log "Pipeline finished at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Log "Total elapsed: $totalElapsed"