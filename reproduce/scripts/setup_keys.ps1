<#
.SYNOPSIS
  Prompts for API keys with hidden input and writes them to ..\.env (never echoed, never logged).

.EXAMPLE
  .\scripts\setup_keys.ps1                      # walk through every key; press Enter to skip one
  .\scripts\setup_keys.ps1 -Only TYPESAFE_API_KEY
  .\scripts\setup_keys.ps1 -Only PERPLEXITY_API_KEY,OPENAI_API_KEY
#>
param([string[]]$Only)

$envFile = Join-Path $PSScriptRoot '..\.env'
$envFile = [System.IO.Path]::GetFullPath($envFile)

# name, where it comes from, when it is needed
$keys = @(
  @{ Name = 'TYPESAFE_API_KEY';   Help = 'console.typesafe.ai/keys   (Jev 1.13 / 1.14)       NEEDED NOW (S0 onward)' },
  @{ Name = 'PERPLEXITY_API_KEY'; Help = 'console.perplexity.ai/project/keys   (Decider)      needed from S4' },
  @{ Name = 'OPENAI_API_KEY';     Help = 'platform.openai.com/api-keys   (LLM baseline + proposer LLM)   needed from S2b' },
  @{ Name = 'VLM_API_KEY';        Help = 'key of your VLM provider (OpenAI-compatible, must return logprobs)   needed from S4' },
  @{ Name = 'VLM_BASE_URL';       Help = 'VLM provider base URL, e.g. https://.../v1   (not secret)' ; Plain = $true },
  @{ Name = 'VLM_MODEL';          Help = 'VLM model ID at that provider   (not secret)' ; Plain = $true },
  @{ Name = 'HF_TOKEN';           Help = 'huggingface.co/settings/tokens   (only to publish the logs dataset later)' },
  @{ Name = 'OPENROUTER_API_KEY'; Help = 'openrouter.ai/settings/keys   (Run 5: Mercury Decide, and d1-ultra / Microsoft-Decision-1 if routed there)' },
  @{ Name = 'CLOUDFLARE_API_TOKEN'; Help = 'dash.cloudflare.com/profile/api-tokens   (Run 5: Clef-flash on Workers AI; token needs Workers AI permission)' },
  @{ Name = 'CLOUDFLARE_ACCOUNT_ID'; Help = 'Cloudflare dashboard > Workers AI > account ID   (not secret)' ; Plain = $true },
  @{ Name = 'LIQUID_API_KEY';     Help = 'Liquid AI console API key   (Run 5: d1-ultra; only if not available via OpenRouter)' },
  @{ Name = 'AZURE_DECISION_API_KEY'; Help = 'Azure AI Foundry deployment key   (Run 5: Microsoft-Decision-1; only if not available via OpenRouter)' },
  @{ Name = 'AZURE_DECISION_ENDPOINT'; Help = 'Azure AI Foundry endpoint URL for that deployment   (not secret)' ; Plain = $true }
)
if ($Only) {
  $valid = $keys | ForEach-Object { $_.Name }
  $bad = $Only | Where-Object { $valid -notcontains $_ }
  if ($bad) {
    # Do not echo what was passed: it may be a pasted secret.
    Write-Host "-Only expects a variable NAME, not the key itself. Nothing was changed." -ForegroundColor Red
    Write-Host "Valid names: $($valid -join ', ')"
    Write-Host "Example: .\scripts\setup_keys.ps1 -Only TYPESAFE_API_KEY   (the script then asks for the key, hidden)"
    exit 1
  }
  $keys = $keys | Where-Object { $Only -contains $_.Name }
}

if (-not (Test-Path $envFile)) {
  Copy-Item (Join-Path $PSScriptRoot '..\.env.example') $envFile
  Write-Host "Created $envFile from .env.example"
}

function Set-EnvLine([string]$Name, [string]$Value) {
  $lines = [System.Collections.Generic.List[string]]::new()
  [string[]]$cur = Get-Content -LiteralPath $envFile -Encoding UTF8
  $done = $false
  foreach ($l in $cur) {
    if ($l -match "^\s*$([regex]::Escape($Name))\s*=") { $lines.Add("$Name=$Value"); $done = $true } else { $lines.Add($l) }
  }
  if (-not $done) { $lines.Add("$Name=$Value") }
  [System.IO.File]::WriteAllLines($envFile, $lines, (New-Object System.Text.UTF8Encoding($false)))
}

foreach ($k in $keys) {
  Write-Host ""
  Write-Host "$($k.Name)" -ForegroundColor Cyan
  Write-Host "  $($k.Help)"
  if ($k.Plain) { $v = Read-Host "  value (Enter to skip)" }
  else {
    $s = Read-Host "  paste key (hidden, Enter to skip)" -AsSecureString
    $b = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
    try { $v = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($b) } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b) }
  }
  if ([string]::IsNullOrWhiteSpace($v)) { Write-Host "  skipped"; continue }
  Set-EnvLine $k.Name $v.Trim()
  Write-Host "  saved ($($v.Trim().Length) characters)" -ForegroundColor Green
}
Write-Host ""
Write-Host "Done. Verify with:  jpl check-keys" -ForegroundColor Yellow
