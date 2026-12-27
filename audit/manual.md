# Manual ID checks

On 26 December 2026 UTC, PowerShell Get-Content and ConvertFrom-Json were used to inspect array membership in five raw reports. These agree with audit/attempts.csv.gz. Each path is relative to sources/reports/. The corresponding SHA-256 and pinned remote URL are in data_manifest.json.

|ID|Report|Raw lists containing the ID|Recorded treatment|
|---|---|---|---|
|astropy__astropy-12907|r2e-gym-Qwen_Qwen3-32B__temp0/0.json|submitted, completed, resolved|1|
|astropy__astropy-12907|nano-agent-Qwen_Qwen3-32B-temp0/0.json|submitted, completed, unresolved|0, explicit failure|
|astropy__astropy-12907|nano-agent-Qwen_Qwen3-32B-temp0/8.json|submitted, empty_patch|0, no repair submitted in this attempt|
|astropy__astropy-14598|r2e-gym-Qwen_Qwen3-32B__temp0/3.json|submitted, error|excluded technical failure|
|django__django-11490|r2e-gym-agentica-org__DeepSWE-preview/8.json|incomplete only|missing, blank score|

No wholly unlisted real issue was found. The synthetic boundary test verifies this additional case.

