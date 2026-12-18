# GitLab master release: Detect writes release.env; Build packages EXE and creates Release.
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Detect", "Build")]
    [string]$Action,

    [string]$ProjectDir = $env:CI_PROJECT_DIR,
    [string]$HeadSha = $env:CI_COMMIT_SHA,
    [string]$DotenvFile = "release.env"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Test-SemverReleaseTag([string]$Tag) {
    return $Tag -match '^v(\d+)\.(\d+)\.(\d+)$'
}

function Get-SemverSortKey([string]$Tag) {
    if ($Tag -notmatch '^v(\d+)\.(\d+)\.(\d+)$') {
        return ,@($Tag, 0, 0, 0)
    }
    return ,@($Tag, [int]$Matches[1], [int]$Matches[2], [int]$Matches[3])
}

function Get-TagsPointingAt([string]$Sha) {
    if (-not $Sha) {
        return @()
    }
    $raw = git tag -l "v*" --points-at $Sha 2>$null
    if (-not $raw) {
        return @()
    }
    return @($raw | Where-Object { Test-SemverReleaseTag $_ })
}

function Resolve-ReleaseTag([string]$Sha) {
    $candidates = @{}
    foreach ($tag in (Get-TagsPointingAt $Sha)) {
        $candidates[$tag] = $true
    }
    $parentLine = (git rev-parse "$Sha^@" 2>$null)
    if ($parentLine) {
        foreach ($parent in ($parentLine -split '\s+')) {
            if (-not $parent) {
                continue
            }
            foreach ($tag in (Get-TagsPointingAt $parent)) {
                $candidates[$tag] = $true
            }
        }
    }
    if ($candidates.Count -eq 0) {
        return $null
    }
    $sorted = $candidates.Keys | Sort-Object {
        $k = Get-SemverSortKey $_
        "{0:D5}.{1:D5}.{2:D5}" -f $k[1], $k[2], $k[3]
    }
    return $sorted[-1]
}

function Invoke-DetectReleaseTag {
    param([string]$Sha, [string]$OutFile)

    git fetch --tags --force 2>$null | Out-Null
    $releaseTag = Resolve-ReleaseTag $Sha
    if ($releaseTag) {
        Write-Host "Detected release tag: $releaseTag"
        Set-Content -Path $OutFile -Value "RELEASE_TAG=$releaseTag" -Encoding ascii
    } else {
        Write-Host "No vX.Y.Z tag on $Sha (or merge parents); build-release will be skipped."
        Set-Content -Path $OutFile -Value "RELEASE_TAG=" -Encoding ascii
    }
}

function Set-PackageVersion {
    param([string]$InitFile, [string]$Semver)

    $text = [System.IO.File]::ReadAllText($InitFile)
    $newText = [regex]::Replace(
        $text,
        '__version__\s*=\s*"[^"]*"',
        "__version__ = `"$Semver`""
    )
    if ($newText -eq $text) {
        throw "Could not update __version__ in $InitFile"
    }
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($InitFile, $newText, $utf8)
    Write-Host "Set __version__ = $Semver in $InitFile"
}

function Invoke-GitLabApi {
    param(
        [string]$Method = "Get",
        [string]$Uri,
        [string]$Token,
        [string]$Body = $null
    )

    $headers = @{
        "PRIVATE-TOKEN" = $Token
    }
    if ($Body) {
        $headers["Content-Type"] = "application/json"
    }
    try {
        if ($Method -eq "Get") {
            return Invoke-RestMethod -Uri $Uri -Headers $headers -Method Get
        }
        return Invoke-RestMethod -Uri $Uri -Headers $headers -Method $Method -Body $Body
    } catch {
        $response = $_.Exception.Response
        if ($response -and [int]$response.StatusCode -eq 404) {
            return $null
        }
        throw
    }
}

function Ensure-GitLabRelease {
    param(
        [string]$ApiBase,
        [string]$ProjectId,
        [string]$Token,
        [string]$ReleaseTag,
        [string]$Description
    )

    $encodedTag = [uri]::EscapeDataString($ReleaseTag)
    $getUrl = "$ApiBase/projects/$ProjectId/releases/$encodedTag"
    $existing = Invoke-GitLabApi -Uri $getUrl -Token $Token
    if ($existing) {
        Write-Host "[OK] Release $ReleaseTag already exists."
        return
    }

    $tagRef = (git rev-parse "$ReleaseTag^{commit}").Trim()
    $releaseBody = (@{
        tag_name = $ReleaseTag
        ref = $tagRef
        name = "Release $ReleaseTag"
        description = $Description
    } | ConvertTo-Json -Compress)
    $createUrl = "$ApiBase/projects/$ProjectId/releases"
    Write-Host "Creating GitLab Release $ReleaseTag (ref $tagRef)..."
    Invoke-GitLabApi -Method Post -Uri $createUrl -Token $Token -Body $releaseBody | Out-Null

    $existing = Invoke-GitLabApi -Uri $getUrl -Token $Token
    if (-not $existing) {
        throw "GitLab Release $ReleaseTag was not created (GET still 404)."
    }
    Write-Host "[OK] Created GitLab Release $ReleaseTag."
}

function Add-ReleaseAssetLink {
    param(
        [string]$ApiBase,
        [string]$ProjectId,
        [string]$Token,
        [string]$ReleaseTag,
        [string]$AssetName,
        [string]$DownloadUrl
    )

    $encodedTag = [uri]::EscapeDataString($ReleaseTag)
    $linkUrl = "$ApiBase/projects/$ProjectId/releases/$encodedTag/assets/links"
    $linkBody = (@{
        name = $AssetName
        url = $DownloadUrl
        link_type = "package"
    } | ConvertTo-Json -Compress)
    Invoke-GitLabApi -Method Post -Uri $linkUrl -Token $Token -Body $linkBody | Out-Null
    Write-Host "[OK] Asset link added to release $ReleaseTag."
}

function Invoke-BuildRelease {
    param([string]$Root, [string]$ReleaseTag)

    $ReleaseTag = $ReleaseTag.Trim()
    if ($ReleaseTag -notmatch '^v(\d+\.\d+\.\d+)$') {
        throw "Unexpected release tag: $ReleaseTag"
    }
    $semver = $Matches[1]
    Write-Host "Release tag: $ReleaseTag (semver $semver)"

    git fetch --tags --force 2>$null | Out-Null

    @("dist", "build", ".venv") | ForEach-Object {
        $path = Join-Path $Root $_
        if (Test-Path $path) {
            Remove-Item -Recurse -Force $path -ErrorAction SilentlyContinue
        }
    }
    Get-ChildItem -Path $Root -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue 2>$null
    Write-Host "Workspace cleaned."

    $uvVersion = $env:UV_VERSION
    if (-not $uvVersion) {
        throw "UV_VERSION is not set"
    }
    pip install "uv==$uvVersion"
    uv sync --frozen --extra mcp

    $runnerEnv = $env:RUNNER_ENV_FILE
    if (-not $runnerEnv) {
        throw "RUNNER_ENV_FILE is not set"
    }
    if (-not (Test-Path $runnerEnv)) {
        throw "FATAL: Runner .env not found at: $runnerEnv"
    }
    Copy-Item -Force $runnerEnv (Join-Path $Root ".env")
    Write-Host "[OK] Copied runner .env"

    $initFile = Join-Path $Root "src/count_and_design/__init__.py"
    Set-PackageVersion -InitFile $initFile -Semver $semver

    uv run pyinstaller count_and_design.spec --clean

    $token = $env:GITLAB_API_TOKEN
    if ([string]::IsNullOrEmpty($token)) {
        throw "GITLAB_API_TOKEN is empty"
    }
    $apiBase = $env:CI_API_V4_URL
    $projectId = $env:CI_PROJECT_ID
    if (-not $apiBase -or -not $projectId) {
        throw "CI_API_V4_URL and CI_PROJECT_ID are required"
    }

    $notesPath = Join-Path $Root "RELEASE_NOTES.md"
    $notes = ""
    if (Test-Path $notesPath) {
        $notes = (Get-Content $notesPath -Raw).Trim()
    }
    if (-not $notes) {
        $notes = "Release $ReleaseTag"
    }

    Ensure-GitLabRelease -ApiBase $apiBase -ProjectId $projectId -Token $token `
        -ReleaseTag $ReleaseTag -Description $notes

    $dist = Join-Path $Root "dist"
    $exe = Get-ChildItem (Join-Path $dist "Count and Design*.exe") | Select-Object -First 1
    if (-not $exe) {
        throw "No EXE found in dist/"
    }
    if ($exe.Name -notlike "*$semver*") {
        throw "EXE name $($exe.Name) does not match release version $semver"
    }

    $safeName = $exe.Name -replace '\s+', '_'
    $encodedName = [uri]::EscapeDataString($safeName)
    $pkgUrl = "$apiBase/projects/$projectId/packages/generic/count-and-design/$ReleaseTag/$encodedName"
    Write-Host "Uploading $($exe.Name) to Generic Package Registry..."
    Invoke-RestMethod -Uri $pkgUrl -Method Put `
        -Headers @{"PRIVATE-TOKEN" = $token} `
        -InFile $exe.FullName

    $downloadUrl = "$apiBase/projects/$projectId/packages/generic/count-and-design/$ReleaseTag/$encodedName"
    Write-Host "Adding asset link to release $ReleaseTag..."
    try {
        Add-ReleaseAssetLink -ApiBase $apiBase -ProjectId $projectId -Token $token `
            -ReleaseTag $ReleaseTag -AssetName $exe.Name -DownloadUrl $downloadUrl
    } catch {
        Write-Host "[WARN] Asset link failed ($($_.Exception.Message)); ensuring release and retrying..."
        Ensure-GitLabRelease -ApiBase $apiBase -ProjectId $projectId -Token $token `
            -ReleaseTag $ReleaseTag -Description $notes
        Add-ReleaseAssetLink -ApiBase $apiBase -ProjectId $projectId -Token $token `
            -ReleaseTag $ReleaseTag -AssetName $exe.Name -DownloadUrl $downloadUrl
    }

    Write-Host "[OK] Release build complete for $ReleaseTag."
}

if (-not $ProjectDir) {
    throw "CI_PROJECT_DIR is required"
}
Set-Location $ProjectDir

switch ($Action) {
    "Detect" {
        Invoke-DetectReleaseTag -Sha $HeadSha -OutFile $DotenvFile
    }
    "Build" {
        $releaseTag = ($env:RELEASE_TAG).Trim()
        if ([string]::IsNullOrWhiteSpace($releaseTag)) {
            throw "RELEASE_TAG is required (set by detect-release-tag dotenv)"
        }
        Invoke-BuildRelease -Root $ProjectDir -ReleaseTag $releaseTag
    }
}