# Single sequential scoring queue (venv_llm, CPU), paraphrase 0, in priority order. Every job is resumable:
# llm_score.py skips requests already in its JSONL checkpoint, so each arm is checkpointed request by request, and jobs
# are item-major, so a job stopped early still leaves complete control/treatment pairs for its first items.
# One process, 4 threads: the machine is shared with other CPU jobs (SetFit, embeddings), and more processes or threads
# made throughput worse (2 / 4 / 8 threads: 21 / 50 / 31 prompt tok/s).
#   powershell -File run_queue.ps1 [-Threads 4] [-From 1]
param([int]$Threads = 4, [int]$From = 1)
$ErrorActionPreference = "Continue"
$env:HF_HUB_OFFLINE = "1"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"; $env:PYTHONIOENCODING = "utf-8"
$py = "C:\Users\user\.jev-prompt-lab\venv_llm\Scripts\python.exe"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$q05 = "Qwen/Qwen2.5-0.5B-Instruct"; $q15 = "Qwen/Qwen2.5-1.5B-Instruct"
$jobs = @(
  # coordinator's headline order, Qwen2.5-0.5B, n=120
  "1|$q05|b77_20|knn20_P100|120",                                   # (1) bare + kNN-20 P=100
  "2|$q05|tweetfin|knn20_P100|120",
  "3|$q05|b77_20|top3_wrong|120",                                   # (3) top-3 neighbour corruption
  "4|$q05|tweetfin|prior_true_all,prior_shuffled|80",               # (4) true vs shuffled priors
  "5|$q05|tweetfin|knn20_P100|120",                                 # finish (1) on tweets
  "6|$q05|tweetfin|prior_true_all,prior_shuffled|120",              # finish (4)
  "7|$q05|b77_20|N101_abs_bare_vs_names_bare,N101_abs_gk_vs_abs_bare|120",   # (5) abstract ids
  "8|$q05|tweetfin|phr_persona|120",                                # (6) persona equivalence
  # remaining planned 0.5B arms
  "9|$q05|b77_20|rand3_wrong,def_what,labelmatched_P100,prior_true_all,prior_shuffled,phr_persona,phr_polite,role_expert,knn20_P5,rand20_P100|120",
  # reprioritised by the coordinator (2026-11-09 00:15): Qwen2.5-1.5B headline arms before the remaining 0.5B arms
  "15|$q15|b77_20|knn20_P100,top3_wrong|120|--dtype fp32up",
  "16|$q15|tweetfin|knn20_P100|120|--dtype fp32up",
  "17|$q15|cfpb|knn20_P100,top3_wrong|60|--dtype fp32up",
  "14|$q05|cfpb|knn20_P100,top3_wrong|60",                          # 0.5B on the same CFPB items, for the size comparison
  "10|$q05|tweetfin|top3_wrong,labelmatched_P100,def_what,N101_abs_bare_vs_names_bare,N101_abs_gk_vs_abs_bare,phr_polite,role_expert,knn20_P5,rand20_P100|120",
  "11|$q05|metatool_c|defs|120",
  "12|$q05|metatool|defs|120",
  "13|$q05|cfpb|prior_true_all,prior_shuffled,def_what,phr_persona,phr_polite,role_expert,N101_abs_bare_vs_names_bare|120",
  "14|$q05|cfpb|knn20_P100,top3_wrong,labelmatched_P100,N101_abs_gk_vs_abs_bare,rand20_P100,knn20_P5|60",
  # extensions
  "18|$q05|cfpb|knn20_P100,top3_wrong,labelmatched_P100,N101_abs_gk_vs_abs_bare,rand20_P100,knn20_P5|120",
  "19|$q15|tweetfin|prior_true_all,prior_shuffled,phr_persona|120|--dtype fp32up",
  "20|$q15|b77_20|N101_abs_bare_vs_names_bare,N101_abs_gk_vs_abs_bare,def_what|120|--dtype fp32up"
)
$log = Join-Path $here "queue.log"
"=== queue start $(Get-Date -Format o) threads $Threads from job $From" | Out-File -Append -Encoding utf8 $log
$started = $false
foreach ($line in $jobs) {                     # start at the first job whose id is $From, then run in LIST order
  $j = $line.Split("|")
  if (-not $started -and [int]$j[0] -ne $From) { continue }
  $started = $true
  $extra = @(); if ($j.Count -gt 5) { $extra = $j[5].Split(' ') }
  "--- job $line $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log
  & $py (Join-Path $here "llm_score.py") --model $j[1] --dataset $j[2] --arms $j[3] --items $j[4] --threads $Threads @extra 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -notmatch "Loading weights|Warning|warn\(|NativeCommandError|CategoryInfo|^At |^\+|^\s*$|RemoteException" } |
    Out-File -Append -Encoding utf8 $log
  "--- exit $LASTEXITCODE $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log
}
"=== queue end $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 $log

