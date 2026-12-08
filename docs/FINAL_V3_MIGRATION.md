# v1.6 / Final Locked v3 migration

The source specification is [Final Locked v3](specs/ViSA_Final_Locked_Implementation_Spec_v3.md). This review branch is based on `8ab20edc539e8995f47949dbe46be1fe790a143c`. The original v1.5 file remains unchanged. Local runtime settings and evaluation images stay outside Git.

## Task migration

| Dataset | Normal | Frozen |
| --- | --- | --- |
| CARGO | `C-F-AFM-GRL-ALIGN`, `C-F-NOAFM`, `C-F-NOGRL`, `C-F-NOALIGN` | `C-Z-VISA-E240`, `C-Z-AFM-GRL-ALIGN` |
| LAGPeR | `L-F-AFM-GRL-ALIGN`, `L-F-NOAFM`, `L-F-NOGRL`, `L-F-NOALIGN` | `L-Z-VISA-E240`, `L-Z-AFM-GRL-ALIGN` |

Legacy `{C,L}-F-FULL` and `{C,L}-Z-FULL` are superseded in the active display. Legacy `{C,L}-Z-PV8` is removed from the active display and claim entry. They keep their original model numbers, specs and artifact identities. Neither checkout nor GitHub registry state loses its historical records. The CARGO older frozen run still has a recorded owner and blocked phase in the remote state. No lease transition is part of this branch.

The main result slots use CARGO JX8 and PV8, LAGPeR official JX8 Top-3 and PV8, and the twelve v3 specs. LAGPeR Top-2 remains in the existing comparison rows. Scores in existing artifacts are preserved. Additional post-processing stays in legacy artifacts and pinned reproduction. New v3 evaluation computes only Plain.

## Operations

Run from the local migration worktree in PowerShell. These commands only list or perform isolated audit work.

```powershell
$workspace = "$env:USERPROFILE\Desktop\新增資料夾\visa-team-workspace"
Set-Location -LiteralPath "$workspace\.local\final-locked-v3"
$py = "$env:USERPROFILE\anaconda3\envs\visa-v75-local\python.exe"
$settings = "$workspace\local.yaml"
& $py -B -X utf8 -m visa_workspace.final_v3.runtime list
& $py -B -X utf8 -m visa_workspace.final_v3.runtime audit --settings $settings
& $py -B -X utf8 -u -m visa_workspace.final_v3.runtime smoke --dataset CARGO --settings $settings
& $py -B -X utf8 -u -m visa_workspace.final_v3.runtime smoke --dataset LAGPeR --settings $settings
& $py -B -X utf8 -u -m visa_workspace.final_v3.frozen_history --settings $settings
& $py -B -X utf8 -m visa_workspace.final_v3.efficiency status
& $py -B -X utf8 -m unittest discover -s tests -p test_final_v3.py -v
```

Isolated evidence is stored under the migration worktree's `.local/v3-audit/`. The v3 operator exposes register, claim, train, resume and Plain, gated by the reviewed source revision, the records in `registry/v3/tasks.json`, all required receipts and the original lease. The twelve formal runs currently have no granted start condition. The GPU probes never produce a formal E0 or E120 checkpoint.

## Review limits

- B2/S19A used **distinct** G and H ReID heads on pre-SSM and post-SSM vectors. Removing VD-SSM makes G and H the same vector. This branch's probe wiring uses a common H head and an F head when Alignment is active. Confirm which historical head initialization to retain for the common H head and whether any duplicate G supervision was intended before marking the new method ready.
- The historical CARGO Frozen PV8 anomaly remains independent of the new E0 smoke. Its published zero Rank-1 values, recorded checksums, and run identity are preserved. Feature health and exact historical evaluator replay are tracked separately from the new model probes.
- The new efficiency task remains unassigned until a team owner and canonical hardware profile are approved. Legacy measurement remains historical evidence. The new probe traces parameter storage consumed by inference and labels the FLOP counter's unsupported operators.
- New reporting shows Plain and retains the reference paper's protocol caveat. The final paper package, signed completion transport, full native historical diagnostic replay, visualization acceptance and published formal results remain subject to their corresponding evidence.
