# Effort log

Budget: 16 hours maximum, data preparation included. Times are local (Africa/Douala).

| Date | Start–End | Hours | Work | Obstacles |
|---|---|---|---|---|
| 2026-11-26 | — | 1.0 | Read the brief, checked laptop specs, accepted model terms, project skeleton | 24 GB LLM download on a limited connection |
| 2026-11-27 | 13:15– | | Downloaded ASR `.nemo` (487 MB, SHA-256 checked against the Hub), Python env (torch 2.2.2), metric code and tests; NeMo and ffmpeg installs postponed (connection) | Intel Mac: last PyTorch wheel is 2.2.2, NeMo ≥ 3.0 needs torch ≥ 2.6; Homebrew ffmpeg needs a full source build on Intel + macOS 26 |
| 2026-12-02 | | | Downloaded the LLM (23.9 GB safetensors, size checked against the Hub), created the repository | |

**Running total:** to be updated at the end of each session.

## Assistance used

- AI coding assistant: used for environment setup commands, first drafts of the metric code and tests, and checking the brief. All code was read, run and can be explained and modified by me.

## Unfinished work

_(filled at the end)_
