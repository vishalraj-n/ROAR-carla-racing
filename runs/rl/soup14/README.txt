actor_soup.npz = element-wise mean of the actor weights of runs/rl/sac14/actor_{350000,400000,450000}.npz
(checkpoints of one low-lr fine-tune, so averaging them is safe). args.json is copied from runs/rl/sac14
(same line, mask, overrides) so make_rl_submission.py can build a folder from it.

Results (2026-11-30, folder with fence guard 1.5, runs/rl/reliab/s14 + c_soup14):
  clean 314.50 x4, 314.55 x2; micro n 42 mean 314.776, paired -0.095 (se 0.014) vs sac13 250k,
  -0.021 (se 0.024) vs sac14 400k; 0 crashes; corner-4 hand-brake taps 4/6-tick @690: 0/6 crashes.
ROAR_Competition/competition_code_apex_rl and _l10 rebuilt from it (previous builds in
runs/rl/folder_backups/*_sac13_250k).
