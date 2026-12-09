# Live progress and resumable 8-GPU jobs

New pilot_sqlite.py writes one JSONL record per finished task, with elapsed_seconds and finished_at_utc. Each worker atomically updates progress_N.json, with completion counts, throughput, and approximate ETA. The launcher prints four-worker progress every 60s.

## Monitor the CURRENT legacy run without restarting

    git pull origin main
    python -u scripts/inspect_city_progress.py --outdir results/boston_300_ses_v3_8gpu --watch 60

The existing old worker processes will not gain timestamps after git pull. The watcher instead reads JSONL and worker logs and derives approximate ETA only after it observes counts increasing. Ctrl+C on the watcher stops just the watcher.

## Resume after old job finishes or is stopped

Run only when the old parent AND all four old workers have exited, in a new eight-GPU allocation:

    export UVI_ROOT=/scratch/project_462001391/xiyanxin/Urban_Visual_Inequality
    unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
    python -u scripts/run_city_4x2.py --city 'Boston city' --cbg-list results/boston_ses_audit/ses_pilot_sample.csv --outdir results/boston_300_ses_v3_8gpu --progress-interval 60 --log-every 10

Use exactly the SAME output directory, CBG list, config, model and prompts. Only successful status=ok tasks are skipped; error/incomplete/unwritten tasks are retried. A torn last JSONL line is recoverable. The old run has no run_manifest.json, so the first new-version resume warns about verifying unchanged inputs. Subsequent resumes reject mismatched sample/config/prompt hashes. Never run two writers against the same shard output. New launchers use a directory lock.

Model weights still must load when resuming and a task interrupted during generation is retried. ETAs are approximate, especially because SAT/STV/FUSION image counts differ. No GPU is needed to run the progress inspector.
