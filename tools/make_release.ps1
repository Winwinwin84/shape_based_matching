# R2: assemble a shm.dll release pack (CPU default; -Gpu adds the CUDA ORT variant).
#
#   powershell tools\make_release.ps1 -BuildDir ..\build_ocr_ocv\Release `
#            -ModelPkgs @("C:\models\pkg_final") -OutDir C:\release
#
# Layout produced (see labview/README.md "CPU station deployment"):
#   <OutDir>\shm-cpu\  shm.dll, opencv_world4140.dll, onnxruntime.dll,
#                      models\<pkg>\..., shm_api.h, LICENSE,
#                      THIRD-PARTY-NOTICES.md, VERSION, labview\README.md
#   <OutDir>\shm-gpu\  same but ORT CUDA build + cuDNN DLLs (-Gpu only)

param(
    [Parameter(Mandatory)] [string]$BuildDir,
    [Parameter(Mandatory)] [string[]]$ModelPkgs,
    [Parameter(Mandatory)] [string]$OutDir,
    [string]$OpenCvBin = "D:\OpenCode\deps\opencv\build\x64\vc16\bin",
    [string]$OrtCpuDir = "D:\OpenCode\deps\onnxruntime\lib",
    [string]$OrtGpuDir = "D:\OpenCode\deps\onnxruntime_gpu\lib",
    [string[]]$CudnnBins = @(),
    [switch]$Gpu
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot

function New-Pack([string]$dest, [string]$ortDir) {
    if (Test-Path $dest) { Remove-Item $dest -Recurse -Force }
    New-Item -ItemType Directory -Force "$dest\models" | Out-Null
    Copy-Item "$BuildDir\shm.dll" $dest
    Copy-Item "$OpenCvBin\opencv_world4140.dll" $dest
    Copy-Item "$ortDir\onnxruntime.dll" $dest
    if ($CudnnBins) {
        foreach ($d in $CudnnBins) { Copy-Item "$d\*.dll" $dest -ErrorAction SilentlyContinue }
    }
    foreach ($p in $ModelPkgs) {
        $name = Split-Path -Leaf $p
        Copy-Item -Recurse $p "$dest\models\$name"
    }
    Copy-Item "$Repo\shm_api.h" $dest
    Copy-Item "$Repo\LICENSE" $dest
    Copy-Item "$Repo\ocr\MODELS.md" "$dest\models\MODELS.md"
    New-Item -ItemType Directory -Force "$dest\labview" | Out-Null
    Copy-Item "$Repo\labview\README.md" "$dest\labview\README.md"
    Copy-Item "$Repo\labview\VULKAN_DECISION.md" "$dest\labview\VULKAN_DECISION.md" -ErrorAction SilentlyContinue
    Copy-Item "$Repo\ocr\USAGE.md" "$dest\labview\OCR_USAGE.md"
    Copy-Item "$Repo\THIRD-PARTY-NOTICES.md" $dest
    $ver = git -C $Repo describe --always --dirty 2>$null
    "$(Get-Date -Format o)  build=$ver  ort=$(if ($Gpu) {'GPU'} else {'CPU'})" | Set-Content "$dest\VERSION"
    $destFull = (Resolve-Path $dest).Path
    # -File: Get-FileHash fails (access denied) on directory items returned by -Recurse
    (Get-ChildItem -Recurse -File $dest | Get-FileHash -Algorithm SHA256 |
        ForEach-Object { "{0}  {1}" -f $_.Hash, $_.Path.Substring($destFull.Length + 1) }) |
        Set-Content "$dest\SHA256SUMS.txt"
    Write-Host "pack written: $dest"
}

New-Pack "$OutDir\shm-cpu" $OrtCpuDir
if ($Gpu) { New-Pack "$OutDir\shm-gpu" $OrtGpuDir }
