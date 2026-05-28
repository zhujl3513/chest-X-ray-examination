# ================================================================
# 胸部X线检测 — 7阶段渐进式训练管线 (纯yolo11l, GPU1, ~15h)
#
# 路线: 7class(head-only refine → push) → 14class(transfer→unfreeze→full→refine→polish)
# 每阶段严格综合早停, 自动追踪上一阶段真实输出目录, 动态覆盖父权重路径
# 修复: S2父路径不存在导致mAP≈0的致命bug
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
$RunDetectDir = "E:\biyesheji\runs\detect"

# === GPU1 环境 ===
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTHONPATH = 'E:\biyesheji\ultralytics'
$env:ULTRALYTICS_NPY_CACHE_DIR = 'E:\biyesheji\datasets\yolo_detection_dataset_v1\npy'

# ================================================================
# Stage定义 (YAML中的model字段可以是占位符, PS会自动覆盖)
# ================================================================
$Stages = @(
    @{Name="s1"; Yaml="pipeline_s1_7class_headonly_896_20260522.yaml";       Suffix="headonly"; Depends=@();    Dataset="7class";  EstMin=90;  Desc="7class head-only refine from best";        ParentOverride=$null},
    @{Name="s2"; Yaml="pipeline_s2_7class_push_896_20260522.yaml";           Suffix="push";     Depends=@("s1"); Dataset="7class";  EstMin=120; Desc="7class aggressive push v2";              ParentOverride=$null},
    @{Name="s3"; Yaml="pipeline_s3_14class_transfer_896_20260522.yaml";      Suffix="transfer";  Depends=@("s2"); Dataset="14class"; EstMin=150; Desc="14class backbone transfer from 7class";    ParentOverride=$null},
    @{Name="s4"; Yaml="pipeline_s4_14class_unfreeze_896_20260522.yaml";      Suffix="unfreeze";  Depends=@("s3"); Dataset="14class"; EstMin=150; Desc="14class partial unfreeze";                 ParentOverride=$null},
    @{Name="s5"; Yaml="pipeline_s5_14class_full_896_20260522.yaml";          Suffix="full";      Depends=@("s4"); Dataset="14class"; EstMin=150; Desc="14class full training";                       ParentOverride=$null},
    @{Name="s6"; Yaml="pipeline_s6_14class_refine_896_20260522.yaml";        Suffix="refine";    Depends=@("s5"); Dataset="14class"; EstMin=120; Desc="14class refine";                                ParentOverride=$null},
    @{Name="s7"; Yaml="pipeline_s7_14class_polish_896_20260522.yaml";        Suffix="polish";    Depends=@("s6"); Dataset="14class"; EstMin=90;  Desc="14class head-only final polish";               ParentOverride=$null}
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
# 自动发现上次训练的实际输出目录
# ================================================================
function Find-LatestRunDir {
    param([string]$SuffixPattern)
    # 扫描 runs/detect/ 下匹配 pipeline_sN_{suffix}_* 的最新目录
    $dirs = Get-ChildItem -Path $RunDetectDir -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "pipeline_*_$SuffixPattern*" } |
        Sort-Object LastWriteTime -Descending
    if ($dirs.Count -gt 0) {
        $best = Join-Path $dirs[0].FullName "weights\best.pt"
        if (Test-Path $best) {
            Write-Log "    [AUTO-DISCOVER] $($dirs[0].Name)/weights/best.pt"
            return $best
        }
    }
    return $null
}

# ================================================================
# Stage执行函数
# ================================================================
function Invoke-TrainingStage {
    param(
        [string]$StageName,
        [string]$YamlFile,
        [string[]]$Depends,
        [string]$ParentOverride,
        [string]$Suffix
    )

    # 检查依赖stage是否通过
    foreach ($dep in $Depends) {
        $depResult = $script:StageResultMap[$dep]
        if ($depResult -ne $true) {
            Write-Log "[$StageName] SKIP: dependency '$dep' failed or not run"
            return $false
        }
    }

    $YamlPath = Join-Path $ConfigDir $YamlFile
    if (-not (Test-Path $YamlPath)) {
        Write-Log "[$StageName] ERROR: YAML not found: $YamlPath"
        return $false
    }

    # ==== 自动发现父权重 ====
    $modelPath = $null
    if ($Depends.Count -gt 0) {
        # 尝试从上一阶段的实际输出找到best.pt
        $parentStage = $Depends[0]
        $parentSuffix = ($Stages | Where-Object { $_.Name -eq $parentStage }).Suffix
        Write-Log "[$StageName] Searching for parent checkpoint from $parentStage ($parentSuffix)..."
        $modelPath = Find-LatestRunDir -SuffixPattern $parentSuffix
        if ($modelPath) {
            Write-Log "[$StageName] FOUND parent: $modelPath"
        } else {
            # 回退：使用上一阶段记录的checkpoint
            $modelPath = $script:StageCheckpointMap[$parentStage]
            if ($modelPath) {
                Write-Log "[$StageName] FALLBACK parent from record: $modelPath"
            } else {
                Write-Log "[$StageName] WARNING: No parent checkpoint found, using YAML model field"
            }
        }
    }

    Write-Log ""
    Write-Log "========================================"
    Write-Log "[$StageName] START | Elapsed: $(Get-Elapsed)"
    Write-Log "[$StageName] YAML: $YamlFile"
    if ($modelPath) { Write-Log "[$StageName] MODEL: $modelPath" }
    Write-Log "========================================"

    $stageStart = Get-Date

    # 构建参数
    $argsList = @("-u", $TrainScript, "--config-yaml", $YamlPath)
    if ($modelPath) {
        $argsList += @("--model", $modelPath)
    }

    $proc = Start-Process -FilePath $PythonExe -ArgumentList $argsList -NoNewWindow -Wait -PassThru

    $exitCode = $proc.ExitCode
    $stageElapsed = [math]::Round(((Get-Date) - $stageStart).TotalMinutes, 1)
    $totalElapsed = Get-Elapsed

    if ($exitCode -eq 0) {
        Write-Log "[$StageName] PASS (exit=0, stage=${stageElapsed}min, total=${totalElapsed})"

        # ==== 自动发现本阶段输出 ====
        Start-Sleep -Seconds 2
        $ownCheckpoint = Find-LatestRunDir -SuffixPattern $Suffix
        if ($ownCheckpoint) {
            $script:StageCheckpointMap[$StageName] = $ownCheckpoint
            Write-Log "[$StageName] OUTPUT: $ownCheckpoint"
        }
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
Write-Log "PIPELINE START: 7 stages / pure yolo11l / GPU1 / AUTO-DISCOVER"
Write-Log "Estimated: ~$TotalEstH hours"
Write-Log "Log: $LogFile"
Write-Log "========================================================="
Write-Log ""

$Passed = 0
$Failed = 0
$Skipped = 0
$script:StageResultMap = @{}
$script:StageCheckpointMap = @{}

for ($i = 0; $i -lt $Stages.Count; $i++) {
    $stage = $Stages[$i]
    $stageNum = $i + 1
    $remaining = 0
    for ($j = $i; $j -lt $Stages.Count; $j++) { $remaining += $Stages[$j].EstMin }
    $remainingH = [math]::Round($remaining / 60, 1)

    Write-Log ""
    Write-Log ">>> STAGE $stageNum/7 $($stage.Name) [$($stage.Dataset)] <<<"
    Write-Log "    $($stage.Desc)"
    Write-Log "    Est: $($stage.EstMin)min | Remaining: ~${remainingH}h"

    $ok = Invoke-TrainingStage -StageName $stage.Name -YamlFile $stage.Yaml `
        -Depends $stage.Depends -ParentOverride $stage.ParentOverride -Suffix $stage.Suffix

    if ($null -eq $ok) {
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
    $cp = $script:StageCheckpointMap[$stage.Name]
    $cpInfo = if ($cp) { " => $(Split-Path (Split-Path $cp -Parent) -Leaf)" } else { "" }
    Write-Log "  $icon Stage $($stage.Name) - $($stage.Desc)$cpInfo"
}

Write-Log ""
Write-Log "=== FINAL MODEL ==="
$finalCP = $script:StageCheckpointMap["s7"]
if ($finalCP -and (Test-Path $finalCP)) {
    Write-Log "  BEST: $finalCP"
    $evalDir = Split-Path (Split-Path $finalCP -Parent) -Parent
    $evalFile = Join-Path $evalDir "evaluation_summary.json"
    if (Test-Path $evalFile) {
        $eval = Get-Content $evalFile -Raw | ConvertFrom-Json
        Write-Log "  test mAP50: $($eval.test.'metrics/mAP50(B)')"
        Write-Log "  test mAP50-95: $($eval.test.'metrics/mAP50-95(B)')"
    }
} else {
    Write-Log "  No final checkpoint - checking S7..."
    $s7cp = Find-LatestRunDir -SuffixPattern "polish"
    if ($s7cp) {
        Write-Log "  FOUND S7: $s7cp"
    } else {
        Write-Log "  Pipeline did not reach S7. Check log for details."
    }
}

Write-Log ""
Write-Log "Pipeline finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Log "Log saved to: $LogFile"