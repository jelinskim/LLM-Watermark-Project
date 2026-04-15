# LLM-Watermark-Project

A study of token-level watermarking for large language model text generation using the Kirchenbauer green-list watermark on **Mistral-7B-v0.1**.

This project builds a paired corpus of **watermarked** and **unwatermarked** generations, evaluates baseline watermark detectability and text quality, applies several post-processing attacks, and studies the trade-off between **robustness**, **detectability**, and **fluency** through a parameter sweep.

> Course project - CIS-482 - Group 11 - 2026

Full documentation can be found here: [Documentation](docs/Documentation.md) 

The results of our completed experiment are within the LLM-Watermark-Project/docs/sample_outputs section of this repo, where all working and complete files live from our run. Otherwise, this repo is set up for a fresh run with the data/ and results/ folders simply acting as structure placeholders.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What This Project Does](#what-this-project-does)
3. [Watermark Configuration](#watermark-configuration)
4. [Repository Structure](#repository-structure)
5. [Workflow Summary](#workflow-summary)
6. [Key Models and Metrics](#key-models-and-metrics)
7. [Expected Outputs](#expected-outputs)
8. [Quick Start](#quick-start)
9. [Notebook Order](#notebook-order)
10. [Important Notes](#important-notes)
11. [Documentation](#documentation)
12. [Built On](#built-on)
13. [Team](#team)

---

## Project Overview

This repository contains a notebook-based pipeline for studying whether a statistical watermark can be embedded into LLM-generated text, detected reliably later, and preserved after the text is changed through paraphrasing, translation, or lightweight editing.

The project uses:
- **Mistral-7B-v0.1** for generation
- **jwkirchenbauer/lm-watermarking** for watermark insertion and detection
- **OPT-1.3B** for perplexity evaluation
- **BERTScore** with `roberta-large` for semantic similarity
- **FLAN-T5-Large** and **MarianMT** for attack generation

This project is intended for **Google Colab Pro** with an **A100 GPU** (High RAM preferred) and a **Hugging Face** token/access for **Mistral-7B**

---

## What This Project Does

The full pipeline is organized into nine notebooks that move from setup to final analysis:

1. validates the environment and imports
2. curates prompts from the C4 dataset
3. generates paired watermarked and unwatermarked text
4. measures baseline watermark detection performance
5. measures baseline text quality
6. creates attacked versions of generated text
7. reruns watermark detection after attack
8. measures attacked-text quality
9. runs a parameter sweep over watermark settings

At the end of the pipeline, the project produces:
- saved JSON artifacts under `data/`
- figures under `results/`
- outputs for analysis

---

## Watermark Configuration

The main experiment uses the following watermark setup:

| Parameter        | Value                       |
|------------------|-----------------------------|
| `gamma`          | `0.25`                      |
| `delta`          | `2.0`                       |
| seeding scheme   | `selfhash`                  |
| z-threshold      | `4.0`                       |
| generator model  | `mistralai/Mistral-7B-v0.1` |

Notebook 09 varies `gamma` and `delta` for analysis; all other notebooks use the main configuration above.

---

## Repository Structure

```text
LLM-Watermark-Project/
    notebooks/
        01_starter_notebook.ipynb
        02_prompt_curation.ipynb
        03_generation.ipynb
        04_detection.ipynb
        05_quality_metrics.ipynb
        06_attack_generation.ipynb
        07_attack_detection.ipynb
        08_attack_quality.ipynb
        09_parameter_sweep.ipynb
    data/
        prompts/
        generated/
        detection/
        quality/
        sweeps/
        attacks/
    docs/
        documentation.md
        sample_outputs/
            data/
            results/
    results/
        baseline/
        attacks/
        sweeps/
    README.md
```

### Folder purpose

- `notebooks/` contains the step-by-step experiment pipeline.
- `data/` stores saved outputs so notebooks do not have to recompute everything in other notebooks, or if an error/crash occurs so we can continue in a new Colab session.
- `results/` stores final figures used for analysis and reporting.
- `docs/` contains all pertinent documentation for this experiment to run.

---

## Workflow Summary

### 1. Setup
The first notebook installs packages, checks the environment, authenticates access where needed, and validates that the watermarking code and model loading process work correctly. Additionally it checks if the required folder structure is present/valid, and if any folders are missing they are created prior to access attempts by later notebooks.

### 2. Prompt Curation
A filtered prompt set is created from C4 and saved to `data/prompts/prompts.json`.

### 3. Paired Generation
For each prompt, the project generates one **watermarked** continuation and one **unwatermarked** continuation. These are saved to `data/generated/full_corpus.json`.

### 4. Baseline Evaluation
The project then measures:
- watermark detector scores and classification metrics
- perplexity differences between watermarked and unwatermarked text
- semantic similarity between paired outputs

### 5. Attack Stage
The generated text is attacked with:
- paraphrasing
- round-trip translation
- random edit operations

### 6. Post-Attack Evaluation
The detector is rerun on attacked text and attacked-text quality is measured.

### 7. Parameter Sweep
Multiple `gamma` and `delta` settings are tested to show the trade-off between stronger watermarking and lower fluency.

---

## Key Models and Metrics

### Generation Model
- `mistralai/Mistral-7B-v0.1`

### Watermarking Implementation
- `jwkirchenbauer/lm-watermarking`

### Quality Metrics
- **Perplexity** using `facebook/opt-1.3b`
- **BERTScore F1** using `roberta-large`

### Attack Models
- Paraphrase: `google/flan-t5-large`
- Translation: `Helsinki-NLP/opus-mt-en-de` and `Helsinki-NLP/opus-mt-de-en`

### Core Detection Metrics
- **True Positive Rate (TPR)**
- **False Positive Rate (FPR)**
- **z-score**
- **ROC / AUC**

---

## Expected Outputs

The project is set up to generate:

### Baseline outputs
- z-score distribution
- ROC curve
- perplexity comparison
- BERTScore histogram

### Attack outputs
- attack TPR comparison
- attack FPR comparison
- z-score distributions after attack
- attacked-text quality plots

### Sweep outputs
- detectability vs quality plot
- robustness vs detectability plot

These are saved under `results/baseline/`, `results/attacks/`, and `results/sweeps/`.

---

## Quick Start

1. Copy the contents of the repo into your root folder on Google Drive.
2. Open the notebooks sub-directory and open the first notebook (`01_starter_notebook.ipynb`) in Google Colab
    - Set the runtime to **GPU** and use an **A100** if available.
3. Request access to `mistralai/Mistral-7B-v0.1` on Hugging Face.
4. Add your Hugging Face token to Colab Secrets as **`HF_TOKEN`**.
5. Excute the first notebook (`01_starter_notebook.ipynb`), wait for it to finish, and then close it.
6. Continue on to run each notebook, in order, once the previous notebook has finished. Repeat until all notebooks have been executed.
7. Verify that each notebook writes its expected JSON outputs to `data/` and figures to `results/` before moving on.
8. Open the results sub-directory for analysis.

For full setup and execution instructions, read the [Documentation](docs/Documentation.md) 

---

## Notebook Order

Run the notebooks in this exact order:

1. `01_starter_notebook.ipynb`
2. `02_prompt_curation..ipynb`
3. `03_generation.ipynb`
4. `04_detection.ipynb`
5. `05_quality_metrics.ipynb`
6. `06_attack_generation.ipynb`
7. `07_attack_detection.ipynb`
8. `08_attack_quality.ipynb`
9. `09_parameter_sweep.ipynb`

This order matters because later notebooks depend on files created by earlier notebooks (some cells are redundent in later notebooks but remain for session checks)

---

## Important Notes

- Use the **`HF_TOKEN`**, which is provided under the keys section in Google Colab, instead of a hardcoded Hugging Face token for security purposes.
- Notebook 01 (`01_starter_notebook.ipynb`), checks if the expected folder structure is in place, and creates the applicable missing folders if any are missing. 
- If you change output paths, notebook order, or expected file names, later notebooks may fail.
- The `data/` folder contents are part of the pipeline.
- The results under `results/` are for later analysis.

---

## Documentation

Detailed setup and execution instructions are provided in:

- [Documentation](docs/Documentation.md) 

That document includes:
- full Colab setup
- Hugging Face access and secrets setup
- notebook-by-notebook instructions
- expected output files
- troubleshooting
- reproducibility notes
- final validation checklist

---

## Built On

- [`jwkirchenbauer/lm-watermarking`](https://github.com/jwkirchenbauer/lm-watermarking)
- `mistralai/Mistral-7B-v0.1`
- `google/flan-t5-large`
- `Helsinki-NLP/opus-mt-en-de`
- `Helsinki-NLP/opus-mt-de-en`
- `facebook/opt-1.3b`
- `roberta-large`

---

## Team

Group 11 - Matt Jelinski, Abdullah A, Ciaran Grabowski, Landon Johnson, Advitya Sawhney.

