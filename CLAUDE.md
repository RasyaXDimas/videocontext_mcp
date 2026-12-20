# Notes for agents

## Run heavy work on Colab, not this PC

This PC is low on resources. Edit code locally, but run anything that loads models
(Whisper, Florence-2, OCR) or processes video on Google Colab through `colab_dev.sh`
(Colab CLI, works only inside WSL). From PowerShell/Git Bash, prefix with `wsl`:

```bash
wsl ./colab_dev.sh up                                  # once per work session (GPU VM + deps)
wsl ./colab_dev.sh run "python test_pipeline_checks.py"
wsl ./colab_dev.sh run "python -c 'import video_pipeline as v, json; print(json.dumps(v.analyze_video_url(\"URL\")[\"audio_info\"]))'"
wsl ./colab_dev.sh get .cache/results/x.json ./x.json  # pull a file back
wsl ./colab_dev.sh down                                # ALWAYS when finished: idle VMs burn compute units
```

- `run` re-uploads the code each time, so it always tests the current local edits.
- Models and pip packages stay on the VM between `run` calls until `down`.
- Check balance with `wsl colab usage`. Default GPU is T4; set `COLAB_GPU=L4` only when needed.
- YouTube often blocks Colab IPs: set `YTDLP_COOKIES_FILE` (upload a cookies file) or test with direct MP4 URLs.
- Quick logic checks that load no models may run locally: `.venv/Scripts/python.exe test_pipeline_checks.py`.

## Output contract

Result JSON keys and values are Indonesian (`judul`, `teks_layar`, `ucapan`, ...) and are part of
the public output: do not rename them. Code, comments and docs are English.
