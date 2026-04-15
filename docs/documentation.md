# Setup and Run Guide

Everything needed to reproduce this project using Google Colab and Google Drive. If any step fails, check the [Troubleshooting](#12-troubleshooting) section before re-running anything - almost every failure we hit during development is documented there.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Prerequisites](#2-prerequisites)
   - 2.1 [Accounts you need](#21-accounts-you-need)
   - 2.2 [Why Colab + A100](#22-why-colab--a100)
3. [Hugging Face Setup](#3-hugging-face-setup)
   - 3.1 [Request access to gated models](#31-request-access-to-gated-models)
   - 3.2 [Create an access token](#32-create-an-access-token)
   - 3.3 [Add the token to Colab Secrets as `HF_TOKEN`](#33-add-the-token-to-colab-secrets-as-hf_token)
4. [Google Drive Setup](#4-google-drive-setup)
   - 4.1 [Create the project folder](#41-create-the-project-folder)
   - 4.2 [Expected folder structure](#42-expected-folder-structure)
5. [Colab Runtime Setup](#5-colab-runtime-setup)
   - 5.1 [Selecting the A100](#51-selecting-the-a100)
   - 5.2 [First-cells boilerplate](#52-first-cells-boilerplate)
6. [Project Conventions](#6-project-conventions)
7. [Running the Notebooks in Order](#7-running-the-notebooks-in-order)
   - 7.1 [Notebook 01 - Starter notebook](#71-notebook-01--starter-notebook)
   - 7.2 [Notebook 02 - Prompt curation](#72-notebook-02--prompt-curation)
   - 7.3 [Notebook 03 - Generation](#73-notebook-03--generation)
   - 7.4 [Notebook 04 - Baseline detection](#74-notebook-04--baseline-detection)
   - 7.5 [Notebook 05 - Quality metrics](#75-notebook-05--quality-metrics)
   - 7.6 [Notebook 06 - Attack generation](#76-notebook-06--attack-generation)
   - 7.7 [Notebook 07 - Attack detection](#77-notebook-07--attack-detection)
   - 7.8 [Notebook 08 - Attack quality](#78-notebook-08--attack-quality)
   - 7.9 [Notebook 09 - Parameter sweep](#79-notebook-09--parameter-sweep)
8. [Total Runtime & Session Management](#8-total-runtime--session-management)
9. [Expected Output Files](#9-expected-output-files)
10. [File Dependency Map](#10-file-dependency-map)
11. [Reproducing from a Crash or Partial Run](#11-reproducing-from-a-crash-or-partial-run)
12. [Troubleshooting](#12-troubleshooting)
13. [What Not to Change Unless Intended](#13-what-not-to-change-unless-intended)
14. [Reproducibility Notes](#14-reproducibility-notes)
15. [Final Validation Checklist](#15-final-validation-checklist)

---

## 1. Overview

This project evaluates token-level watermarking for LLM-generated text. The workflow creates a paired corpus of watermarked and unwatermarked Mistral-7B outputs, measures baseline detection and quality, applies multiple attacks, and then tests how well the watermark survives those attacks.

The nine notebooks are intended to be run sequentially in **Google Colab** on an **A100 GPU**. Many later notebooks depend directly on files written by earlier notebooks, so order matters.

The results of our completed experiment are within the LLM-Watermark-Project/docs/sample_outputs section of this repo, where all working and complete files live from our run. Otherwise, this repo is set up for a fresh run with the data/ and results/ folders simply acting as structure placeholders.

---

## 2. Prerequisites

### 2.1 Accounts you need

- A **Google account** with **Colab Pro** and Google Drive access. Several notebooks exceed the free tier's session limits.
- A **Hugging Face** account. You need to be logged in and have your access request approved for Mistral-7B before the model can be downloaded. More information on gaining this token is discussed below in the [Hugging Face Setup](#3-hugging-face-setup) section.
- A copy of this repo, or the ability to upload the nine notebooks to Colab directly.

### 2.2 Why Colab + A100

Notebook 03 (generation), notebook 06 (attack generation), and notebook 9 (parameter sweep) all load large models into GPU memory alongside the watermark logits processor, or have runtimes that exceed several hours. We tested the full pipeline on an A100 (80 GB) - that is the supported configuration.

---

## 3. Hugging Face Setup

### 3.1 Request access to gated models

Mistral-7B is the only model in the pipeline that is gated behind a usage agreement, but if Hugging Face has added gating on any of the others since this was written, request access to each one:

- [`mistralai/Mistral-7B-v0.1`](https://huggingface.co/mistralai/Mistral-7B-v0.1) - **required**
- `facebook/opt-1.3b` - perplexity
- `google/flan-t5-large` - paraphrase attack
- `Helsinki-NLP/opus-mt-en-de` and `Helsinki-NLP/opus-mt-de-en` - translation attack
- `roberta-large` - BERTScore

For Mistral specifically: on the model page, click **"Agree and access repository"**, fill in the form, and wait for approval (usually instant, sometimes a few hours). Reload the page - you should see the file browser instead of the access form. If you skip this, notebook 03 will fail.

### 3.2 Create an access token

1. Go to <https://huggingface.co/settings/tokens>.
2. Click **"Create new token"**.
3. Name it something like `colab-watermark`, give it the **Read** role, and create it.
4. Copy the `hf_...` token string. You will not be able to view it again after leaving the page, so keep it safe.

### 3.3 Add the token to Colab Secrets as `HF_TOKEN`

**Every notebook in this repo reads the token from Colab Secrets under the key `HF_TOKEN`. Do not hard-code the token into any cell.**

To add the secret:

1. Open any notebook in Colab.
2. Click the **key icon** in the left sidebar ("Secrets").
3. Click **"+ Add new secret"**.
4. Name: `HF_TOKEN` (exact spelling, case-sensitive).
5. Value: paste your `hf_...` token.
6. Toggle **"Notebook access"** on for each notebook that needs it - or leave it on globally.

The login block in each notebook looks like this:

```python
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get('HF_TOKEN'))
```

---

## 4. Google Drive Setup

All notebooks read and write under a single base path so they can hand data off to each other between Colab sessions.

### 4.1 Create the project folder

1. Open Google Drive.
2. Create a folder named **`LLM-Watermark-Project`** at `My Drive/LLM-Watermark-Project`.
3. Notebook 01 (`01_starter_notebook.ipynb`) should create all sub-folders automatically, if any are missing. If any errors occur due to missing directories then manually create/verify the folder structure as shown in the [Expected folder structure](#42-expected-folder-structure) section below.

The base path used in every notebook is: "/content/drive/MyDrive/LLM-Watermark-Project"

If you want to store the project somewhere else, you will need to review each notebook and change the paths.

### 4.2 Expected folder structure

A fresh folder structure should be as follows:

```text
LLM-Watermark-Project/
   notebooks/                        # Colab Notebooks to run
      01_starter_notebook.ipynb
      02_prompt_curation.ipynb
      03_generation.ipynb
      04_detection.ipynb
      05_quality_metrics.ipynb
      06_attack_generation.ipynb
      07_attack_detection.ipynb
      08_attack_quality.ipynb
      09_parameter_sweep.ipynb
   data/                             # Only empty folders
      prompts/
      generated/
      detection/
      quality/
      sweeps/
      attacks/
   docs/
      documentation.md               # Full documentation
      sample_outputs/                # Data and results from our completed experiment
         data/
         results/
   results/                          # Only empty folders
      baseline/
      attacks/
      sweeps/
```

After a full run, the updated file structure should look like this:

```text
LLM-Watermark-Project/
   data/
      prompts/
         prompts.json                # from notebook 02
      generated/
         checkpoint.json             # from notebook 03 - resume state
         full_corpus.json            # from notebook 03 - watermarked + unwatermarked completions 
      detection/
         baseline_scores.json        # from notebook 04
      quality/
         baseline_quality.json       # from notebook 05
      attacks/
         attacked_corpus.json        # from notebook 06
         attack_detection.json       # from notebook 07
         attack_quality.json         # from notebook 08
      sweeps/
          sweep_results.json         # from notebook 09
   results/
      baseline/           
         roc.png                     # from notebook 04
         zscore_dist.png             # from notebook 04     
         bertscore_hist.png          # from notebook 05
         perplexity_box.png          # from notebook 05  
      attacks/                     
         attack_fpr_bar.png          # from notebook 07
         attack_tpr_bar.png          # from notebook 07
         attack_z_box.png            # from notebook 07
         attack_perplexity_bar.png   # from notebook 08
         attack_bertscore_bar.png    # from notebook 08
      sweeps/                      
         detect_vs_quality.png       # from notebook 09
         robust_vs_detect.png        # from notebook 09
```

---

## 5. Colab Runtime Setup

### 5.1 Selecting the A100

1. Open a notebook in Colab.
2. **Runtime > Change runtime type**.
3. Hardware accelerator: **A100 GPU**.
4. High-RAM: Toggled **On**.
5. Click **Save**.

Verify the A100 is actually attached by running `!nvidia-smi` in the first cell. You should see `NVIDIA A100` in the header. If you see a T4 or L4, Colab downgraded you because A100s were not available - either wait and retry, or accept the longer runtimes.

### 5.2 First-cells boilerplate

Every notebook starts with a cell to mount the Drive and most notebooks also reuse cells 2 and 3 to install dependencies and load Mistral. This is already in the notebooks, you don't need to add them. 

In order:

**Cell 1 - Mount Drive and check the GPU:**

```python
from google.colab import drive
drive.mount('/content/drive')
!nvidia-smi
```

**Cell 2 - Clone the watermarking repo and install dependencies:**

```python
import os
os.chdir('/content')
!git clone https://github.com/jwkirchenbauer/lm-watermarking.git
!pip install transformers accelerate sentencepiece protobuf scipy
!pip install torch
import sys
sys.path.insert(0, '/content/lm-watermarking')
from extended_watermark_processor import WatermarkLogitsProcessor, WatermarkDetector
print('Watermark imports successful!')
```

**Cell 3 - Log in to Hugging Face and load Mistral:**

```python
from huggingface_hub import login
login(token='HF_TOKEN') # Stored in Colab
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
model_name = 'mistralai/Mistral-7B-v0.1'
print(f'Loading {model_name}...')
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map='auto'
)
print(f'Model loaded on {model.device}')
```

Notebooks **02, 05, 06, 08** do not need cell 3 - they either don't need a model at all (02) or load different models in their own cells (OPT-1.3B, FLAN-T5, MarianMT, RoBERTa). They still need cells 1 and 2 for Drive access and the watermark imports.

---

## 6. Project Conventions

**Token handling.** Utilize secrets within Colab to store the Hugging Face token as HF_TOKEN. This is because:

- the project expects secure token injection through Colab Secrets
- shared notebooks should not contain personal tokens
- GitHub-safe notebook versions should continue using `HF_TOKEN`

**Notebook order matters.** Do not jump around. Later notebooks expect earlier outputs to already exist on Drive within their expected location(s).

**Saved outputs are part of the pipeline.** Files written into `data/` are not optional - they are the artifacts that make the later stages work.

**Results folders are expected.** Figures under `results/` are generated from notebook outputs and are used for analysis.

---

## 7. Running the Notebooks in Order

**Run the notebooks in numerical order, 01 through 09.** Each one writes a JSON file that the next one reads. Skipping ahead will fail with a `FileNotFoundError` or load stale data.

### 7.1 Notebook 01 - Starter notebook

**Purpose:** verify that Colab, Drive, the A100, Hugging Face auth, and the watermark library are all wired up correctly before you spend compute hours on generation.

**Runtime:** A few minutes (mostly the Mistral-7B download).

**What it does:**
- Mounts Drive, checks the GPU.
- Clones `lm-watermarking` and installs dependencies.
- Loads Mistral-7B using the `HF_TOKEN` secret.
- Generates a single watermarked sentence and runs the detector on it.

**Success criterion:** the final cell prints a z-score **> 4.0** for the watermarked sentence. If it prints a z below 4, the watermark processor is not being applied - stop and debug before continuing. If this notebook fails, the rest of the pipeline will also fail.

### 7.2 Notebook 02 - Prompt curation

**Purpose:** build the prompt dataset that is used in the later notebooks, filtered from the C4 dataset.

**Runtime:** < 1 minute.

**Output:** `data/prompts/prompts.json`.

**What to verify:** the prompt count looks correct, prompts are not empty or malformed, and the file was written to the expected path.

**Note:** this notebook is deterministic and uses a fixed random seed. If you re-run it you will get the same prompts back. Do not re-run it after notebook 03 has started.

### 7.3 Notebook 03 - Generation

**Purpose:** generate a watermarked and an unwatermarked Mistral-7B completion for each prompt. This is one of the most expensive notebook in the project, in terms of realtime and compute time.

**Runtime:** ~4 hours on an A100.

**Outputs:** `data/generated/full_corpus.json` and `data/generated/checkpoint.json` (resume state if Colab crashes or the session is terminated).

**Important behavior:**

- Checkpoints are written every 25 prompts. **Do not interrupt the cell between checkpoints** - you will lose up to 24 prompts of work if the cell or session runs into any errors.
- If Colab disconnects, re-run the same cell. It will load `checkpoint.json` and resume from the last saved prompt.
- You will see a lot of `Setting pad_token_id to eos_token_id:2` warnings. These are not an issue.

**Sanity check after running:**

Run the cell labeled: 

```python
# ===== CELL: Sanity checks =====
```
This will perform the following checks on the corpus and determine the validity:

- Check 1: Count
- Check 2: Token lengths
- Check 3: Quick detection test on 20 random samples


Expected: **0 errors, average tokens between 200 and 250** for both fields. If more than 5 entries are errored, re-run the cell - the resume logic will retry only the failed prompts.

### 7.4 Notebook 04 - Baseline detection

**Purpose:** run `WatermarkDetector` on every completion in `full_corpus.json` and compute TPR / FPR at `z_threshold = 4.0`, plus an ROC curve and z-score histograms.

**Runtime:** ~15 minutes. Needs Mistral's tokenizer (not the full model, but cell 3 loads it anyway for convenience).

**Outputs:** `data/detection/baseline_scores.json`, plus ROC and z-histogram PNGs in `results/baseline/`.

**Why it exists:** this notebook answers the main question of whether the watermark is detectable on clean text.

### 7.5 Notebook 05 - Quality metrics

**Purpose:** measure whether the watermark degraded output quality, using OPT-1.3B perplexity and RoBERTa-large BERTScore (watermarked vs unwatermarked for the same prompt, paired).

**Runtime:** ~30 minutes.

**Outputs:** `data/quality/baseline_quality.json`, paired *t*-test results, Cohen's *d*, and quality plots in `results/baseline/`.

Only uses OPT-1.3B and RoBERTa-large

### 7.6 Notebook 06 - Attack generation

**Purpose:** attack every completion (watermarked **and** unwatermarked) with three attack types.

**Runtime:** ~6 hours total.

**Output:** `data/attacks/attacked_corpus.json`.

**Important behavior:**

- You do not need Mistral for this notebook.
- The `HF_TOKEN does not exist` warning is nothing to worry about if it shows up here, because FLAN-T5 and MarianMT are public.

### 7.7 Notebook 07 - Attack detection

**Purpose:** re-run the watermark detector on every attacked completion and measure TPR-under-attack and FPR-under-attack per attack type.

**Runtime:** ~30 minutes.

**Outputs:** `data/attacks/attack_detection.json`, plus PNGs in `results/attacks/` - a TPR/FPR bar chart per attack and z-distributions under each attack.

### 7.8 Notebook 08 - Attack quality

**Purpose:** measure how much each attack actually changed the text, using BERTScore between the attacked watermarked text and the original watermarked text.

**Runtime:** ~25 minutes.

**Output:** `data/attacks/attack_quality.json`, plus bar charts in `results/attacks/`.

**Needs cell 1 only** - just Drive. Loads RoBERTa-large internally.

**Note on the RoBERTa load warning:** you will see a block about `UNEXPECTED` and `MISSING` keys when RoBERTa loads. This is normal, ignore it.

### 7.9 Notebook 09 - Parameter sweep

**Purpose:** vary γ and δ across five configurations and map the robustness/quality trade-off. The five configs form a cross around the default (γ=0.25, δ=2.0): two variations of γ, two of δ, plus the center.

**Runtime:** ~6 hours.

**Output:** `data/sweeps/sweep_results.json` and a heatmap PNG in `results/sweeps/`.

**Needs cells 1, 2, and 3** - this notebook does mini-generations per config, so it needs Mistral loaded.

---

## 8. Total Runtime & Session Management

| Notebook | Runtime     | Needs Mistral? |
| -------- | ----------- | -------------- |
| 01       | ~3 min      | Yes            |
| 02       | < 1 min     | No             |
| 03       | ~4 hr       | Yes            |
| 04       | ~15 min     | Yes            |
| 05       | ~30 min     | No             |
| 06       | ~6 hr       | No             |
| 07       | ~30 min     | Yes            |
| 08       | ~25 min     | No             |
| 09       | ~6 hours    | Yes            |

**Total: roughly 17-18 hours of A100 time.**

Colab Pro gives you 12-hour sessions but a ~90-minute idle timeout. Notebooks 03, 06, and 09 are the only ones long enough to be at risk - keep the tab focused, use a keep-alive extension, or split the work across sessions.

---

## 9. Expected Output Files

By the end of a successful run, you should have:

### Prompt data
- `data/prompts/prompts.json`

### Generated corpus
- `data/generated/full_corpus.json`
- `data/generated/checkpoint.json`

### Baseline evaluation
- `data/detection/baseline_scores.json`
- `data/quality/baseline_quality.json`

### Attacks
- `data/attacks/attacked_corpus.json`
- `data/attacks/attack_detection.json`
- `data/attacks/attack_quality.json`

### Sweep
- `data/sweeps/sweep_results.json`

### Figures
- plots under `results/baseline/`
- plots under `results/attacks/`
- plots under `results/sweeps/`

---

## 10. File Dependency Map

| File                                     | Produced by | Consumed by      |
| ---------------------------------------- | ----------- | ---------------- |
| `data/prompts/prompts.json`              | 02          | 03               |
| `data/generated/full_corpus.json`        | 03          | 04, 05, 06       |
| `data/detection/baseline_scores.json`    | 04          | report           |
| `data/quality/baseline_quality.json`     | 05          | report           |
| `data/attacks/attacked_corpus.json`      | 06          | 07, 08           |
| `data/attacks/attack_detection.json`     | 07          | report           |
| `data/attacks/attack_quality.json`       | 08          | report           |
| `data/sweeps/sweep_results.json`         | 09          | report           |

---

## 11. Reproducing from a Crash or Partial Run

If you already have a partial `full_corpus.json` or `attacked_corpus.json` and need to recover:

1. **Don't delete anything on Drive.** Both notebooks either resume from their output file (03) or overwrite it (06).
2. For notebook 03, just re-run the generation cell. It picks up from the last checkpoint.
3. For notebook 06, check how far it got:
   ```python
   import json
   with open('/content/drive/MyDrive/LLM-Watermark-Project/data/attacks/attacked_corpus.json') as f:
       ac = json.load(f)
   print('paraphrase done:', sum('wm_paraphrase' in e for e in ac))
   print('translate done:', sum('wm_translate' in e for e in ac))
   print('edit done:', sum('wm_edit_20' in e for e in ac))
   ```
   Then run only the attack cells that aren't complete yet.
4. Notebooks 04, 05, 07, 08are cheap enough to re-run.
5. Notebook 9 goes through multiple configs and does not have a recovery for fails, you need to rerun it completely.

---

## 12. Troubleshooting

**`The secret HF_TOKEN does not exist in your Colab secrets`**
Expected for public models (OPT, FLAN-T5, MarianMT, RoBERTa) - safe to ignore. **Fatal** for notebook 03 because Mistral-7B is gated. Go back to [section 3.3](#33-add-the-token-to-colab-secrets-as-hf_token).

**`OSError: ... 401 Client Error` when loading Mistral-7B**
Your token is set but you have not been granted access to the model. Go to the Mistral-7B model page and click "Agree and access repository". Wait a few minutes, then retry.

**`CUDA out of memory` in notebook 03**
Check `!nvidia-smi` - you probably got downgraded to a T4 or V100. Change the runtime type back to A100. If an A100 isn't available, close the session and try again in a few minutes.

**`Setting pad_token_id to eos_token_id:2` printed hundreds of times**
Normal. It prints on every generate call.

**`tie_word_embeddings` warning when FLAN-T5 loads in notebook 06**
Does not affect outputs. Ignore.

**RoBERTa `UNEXPECTED / MISSING` keys in notebook 08**
Normal - `bert-score` only uses the encoder and drops the LM head. Ignore.

**Colab disconnected mid-run**
- Notebook 03: just re-run the generation cell. Resume logic loads `checkpoint.json` automatically.
- Notebook 06: no resume logic. Re-run the attack cell you were on from the start. If you were on translation with paraphrase already done, skip the paraphrase cell and start from translation.
- Notebook 09: no resume logic. Re-run the entire cell or notebook if required.
- All other notebooks: fast enough to re-run end-to-end.

**`FileNotFoundError: ... full_corpus.json` (or any other JSON)**
You skipped ahead. Go back and run the previous notebook first.

**Path issues after uploading the repo to Colab**
Verify where the project folder was uploaded and make sure the notebooks are running from the expected working directory. Keep the `LLM-Watermark-Project/` folder layout unchanged whenever possible.

---

## 13. What Not to Change Unless Intended

Do not change the following - each of them will either break the pipeline or make results incomparable to the committed baseline:

- **Notebook execution order** - later notebooks depend on earlier outputs.
- **The `HF_TOKEN` usage** - every notebook reads the token from Colab Secrets.
- **Expected file paths under `data/` and `results/`** - the notebooks use them as the integration layer between stages.
- **Generation settings in notebook 03** - temperature, top-p, repetition penalty, and max new tokens were chosen to match the paired watermarked/unwatermarked comparison.
- **Primary watermark settings** (γ=0.25, δ=2.0, seeding_scheme='selfhash', z_threshold=4.0) - notebook 09 is the *only* place these should vary.
- **Output filenames consumed by downstream notebooks** - if you change this you need to follow the line and change all dependent notebook filenames in their respective cells.
- **Attack definitions in notebook 06** - if you change the paraphrase prompt or the translation language pair, the attack-quality numbers in notebook 08 are no longer comparable.

---

## 14. Reproducibility Notes

To keep your results consistent with the intended project behavior:

- Keep the notebook order unchanged.
- Don't alter model names unless you intentionally want a different experiment.
- Keep the primary watermark settings unchanged for the main run.
- Preserve fixed seeds where already set (notebook 02's prompt sampling is seeded).
- Use the same prompt count unless you intentionally want a different corpus size.
- Don't rename expected JSON output files unless you also update downstream code.

The parameter sweep notebook (09) is the one place where changing watermark parameters is expected. Notebooks 01-08 should remain stable if you want comparable results.

---

## 15. Final Validation Checklist

Before calling the project complete, confirm all of the following:

### Environment
- [ ] A100 attached (verified by `!nvidia-smi`)
- [ ] Hugging Face token added as `HF_TOKEN` in Colab Secrets
- [ ] Mistral-7B access request approved on Hugging Face
- [ ] All setup cells completed successfully

### Data files on Drive
- [ ] `data/prompts/prompts.json`
- [ ] `data/generated/full_corpus.json` (~500 entries, 0 errors)
- [ ] `data/detection/baseline_scores.json`
- [ ] `data/quality/baseline_quality.json`
- [ ] `data/attacks/attacked_corpus.json` (all three attack types present)
- [ ] `data/attacks/attack_detection.json`
- [ ] `data/attacks/attack_quality.json`
- [ ] `data/sweeps/sweep_results.json`

### Figures
- [ ] Plots under `results/baseline/`
- [ ] Plots under `results/attacks/`
- [ ] Plots under `results/sweeps/`

### Sanity checks
- [ ] Notebook 01 smoke test printed a z-score > 4.0
- [ ] `full_corpus.json` has both `watermarked` and `unwatermarked` fields populated
- [ ] Average token counts in `full_corpus.json` are between 200 and 250
- [ ] Attacked outputs exist for paraphrase, translation, and edit (all three)
- [ ] Later notebooks ran without missing-input errors

If all of the above are true, the project is fully runnable and reproducible.
