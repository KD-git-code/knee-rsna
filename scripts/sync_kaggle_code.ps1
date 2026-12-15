<#
.SYNOPSIS
    Sync the local src/ package to the Kaggle dataset "krishnealdutta/rsna-knee-code".
.PARAMETER Message
    Version message passed to `kaggle datasets version` (default: "Update src code").
.PARAMETER Create
    Create the Kaggle dataset for the first time instead of pushing a new version.
#>
[CmdletBinding()]
param(
    [string]$Message = "Update src code",
    [switch]$Create
)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$SrcDir = Join-Path $RepoRoot "src"
$StagingDir = Join-Path $RepoRoot "kaggle_staging"

if (-not (Test-Path $SrcDir)) {
    throw "Source directory not found: $SrcDir"
}

if (Test-Path $StagingDir) {
    Remove-Item -Path $StagingDir -Recurse -Force
}

try {
    New-Item -ItemType Directory -Path $StagingDir | Out-Null

    # Copy src/ while excluding Python caches
    $DestSrcDir = Join-Path $StagingDir "src"
    New-Item -ItemType Directory -Path $DestSrcDir | Out-Null
    Copy-Item -Path (Join-Path $SrcDir "*") -Destination $DestSrcDir -Recurse -Force -Exclude "__pycache__", "*.pyc", "*.pyo"
    Get-ChildItem -Path $DestSrcDir -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force

    # Copy weak_labels_raw.jsonl if present so Kaggle notebooks can read it directly
    $WeakLabelsSrc = Join-Path (Join-Path $RepoRoot "data") "weak_labels_raw.jsonl"
    if (Test-Path $WeakLabelsSrc) {
        $DestDataDir = Join-Path $StagingDir "data"
        New-Item -ItemType Directory -Path $DestDataDir | Out-Null
        Copy-Item -Path $WeakLabelsSrc -Destination (Join-Path $DestDataDir "weak_labels_raw.jsonl") -Force
    }

    # Write dataset-metadata.json (UTF-8 without BOM for Kaggle CLI compatibility)
    $Metadata = @{
        title    = "RSNA Knee Code"
        id       = "krishnealdutta/rsna-knee-code"
        licenses = @(@{ name = "CC0-1.0" })
    } | ConvertTo-Json -Depth 4

    $MetadataPath = Join-Path $StagingDir "dataset-metadata.json"
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($MetadataPath, $Metadata, $Utf8NoBom)

    if ($Create) {
        Write-Host "Creating Kaggle dataset from $StagingDir..."
        & kaggle datasets create -p $StagingDir --dir-mode zip
    }
    else {
        Write-Host "Uploading new Kaggle dataset version ($Message)..."
        & kaggle datasets version -p $StagingDir -m $Message --dir-mode zip
    }

    if ($LASTEXITCODE -ne 0) {
        throw "Kaggle CLI failed with exit code $LASTEXITCODE"
    }
}
finally {
    if (Test-Path $StagingDir) {
        Remove-Item -Path $StagingDir -Recurse -Force
    }
}
