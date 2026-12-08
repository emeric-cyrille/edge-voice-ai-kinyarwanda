# Effort log

Budget of the test: 16 hours at most, data preparation included.

## Time spent and obstacles

The hours are approximate, rounded to half an hour. They count the time I worked, not the downloads or the benchmark runs that ran on their own.

| Date | Hours | Work | Obstacles |
|---|---|---|---|
| 2026-11-26 | 1.0 | Read the brief, checked the laptop, accepted the terms of the models, project skeleton | 24 GB language model to download on a limited connection |
| 2026-11-27 | 1.0 | Downloaded the ASR model (487 MB, SHA-256 checked against the Hub). Python environment with PyTorch 2.2.2. Metric code and its tests | The last PyTorch for Intel Macs is 2.2.2, and NeMo 3 needs a newer one. Homebrew cannot install ffmpeg on this Mac without building everything from source |
| 2026-12-02 | 3.0 | Downloaded the language model (23.9 GB). Got NeMo 2.4.1 to run on PyTorch 2.2.2, first run of the ASR. Conversion of the language model to GGUF (BF16), done twice. Series 1 prompts and the 10 FLEURS clips frozen | NeMo imports a module that PyTorch 2.2.2 does not have. pyarrow asked for NumPy 2. The converter could not read the tokenizer file of Gemma 4. After the first conversion the model never stopped answering: 11 chat tokens were stored as plain text. On 2 s of silence the ASR wrote a word. The first selection of clips lasted 107.7 s, under the 2 minutes required: minimum length raised to 11 s before any transcription |
| 2026-12-03 | 1.0 | Quantization to Q4_0. Measurements of the ASR and of the Q4_0 model. First version of the app, tried with the real models: answer, silent file, invalid file, cancel | The reference of clip rw_03 does not match its audio, seen after the measurement: the set was left as it was |
| 2026-12-04 | 2.0 | App interface. Checked that my ASR call gives the same text as NeMo's own function on the 10 clips | In the app, the model repeated the same word when the speech was not a question: fixed with an instruction around the transcript |
| 2026-12-05 | 1.0 | Measurements of the baseline (BF16) with every other application closed. Rubric scores of series 1, comparison table. Partner logos in the app | The baseline takes 24.3 GB of the 32 GB. Its file does not stay in the system cache, so the load times are not fully comparable |
| 2026-12-06 | 1.5 | Series 2 prompts from published datasets, automatic answer checks, measurements and scores of series 2. App colours, screenshots. Start of the report | Some AfriQA references are wrong or out of date: 4 items skipped, reasons recorded in the file. The BF16 runs were irregular in series 2 (down to 0.28 tokens/s) |
| 2026-12-07 | 1.0 | Report | |
| 2026-12-08 | 3.5 | Report, then its English version. README, setup script with exact versions, repository clean-up | Listing exact versions showed a conflict between two packages (datasets and pyarrow), so the script installs the list as it is, without dependency resolution |

**Total: about 15 hours.**

## Unfinished work

- No review by a Kinyarwanda speaker: the series 1 prompts, my reading of the answers and the rubric scores still have to be confirmed.
- The ASR was not reduced. Only the language model was, because it is the one that limits memory and speed. The planned ONNX export with 8-bit quantization of the ASR was not tried.
- Q4_0 was not compared with other formats (Q8_0, Q4_K_M).
- No cold-start load times. The load times of the two versions are not fully comparable.
- The slowdown of the BF16 model in series 2 is explained by a lack of memory, but this was not verified.
- Clip rw_03 was kept in the frozen set although its reference does not match the audio. It was not replaced.
- Nothing was tested on a phone or on another computer.
- `setup.sh` was checked step by step and with a dry run of the package lists, not with a full install on a clean machine.
