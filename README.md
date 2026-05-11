# Reinforcement Learning Methods for Fine-tuning of Large Language Models

> *Fino podešavanje velikih jezičkih modela metodama učenja podsticanjem*  
> Master's thesis — School of Electrical Engineering, University of Belgrade, 2025

This thesis investigates how **Supervised Fine-Tuning (SFT)** and **Group Relative Policy Optimization (GRPO)** improve mathematical reasoning in small language models. Two Gemma-3 variants (270M and 1B parameters) are fine-tuned on the GSM8K benchmark using the [Unsloth](https://github.com/unslothai/unsloth) framework for efficient training on a single A100 GPU.

---

## Abstract

Recent advances in reinforcement learning from verifiable rewards (RLVR) have shown that language models can develop chain-of-thought reasoning through reward-signal training alone. This thesis applies GRPO — a reward-weighted policy gradient method — to Gemma-3 instruction-tuned models and compares it against supervised format learning (SFT) and a combined SFT+GRPO pipeline on the GSM8K math reasoning benchmark. Results show a strong model-size effect: the 1B model benefits greatly from GRPO (63% Pass@8 answer extraction), while the smaller 270M model is better served by the combined SFT+GRPO pipeline (16% Pass@8). Across both sizes, SFT achieves near-perfect format compliance but yields the lowest answer accuracy, suggesting that strict structural supervision competes with answer optimization during subsequent RL training.

---

## Results

Evaluation on 100 GSM8K test examples, generating 8 samples per prompt.

### Gemma-3 270M

| Model    | Format P@8 | Format Maj@8 | Answer P@8 | Answer Maj@8 | Extracted P@8 | Extracted Maj@8 |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| Base     | 64% | 16% | 13% | 1%  | 0%  | 0%  |
| SFT      |100% | 70% | 8%  | 0%  | 2%  | 0%  |
| GRPO     | 99% | 93% | 14% | 1%  | 5%  | 0%  |
| **SFT+GRPO** |**100%**|**100%**|**17%**| 0% |**16%**| 0% |

### Gemma-3 1B

| Model    | Format P@8 | Format Maj@8 | Answer P@8 | Answer Maj@8 | Extracted P@8 | Extracted Maj@8 |
|----------|:---:|:---:|:---:|:---:|:---:|:---:|
| Base     | 32% | 4%  | 59% | 32% | 0%  | 0%  |
| SFT      |100% |100% | 56% | 11% | 40% | 4%  |
| **GRPO** |**99%**|**94%**|**65%**|**40%**|**63%**|**34%**|
| SFT+GRPO |100% |100% | 46% | 9%  | 44% | 9%  |

**Key takeaway:** Model scale drives which strategy wins. For the 1B model, GRPO alone achieves the best answer extraction (63% P@8). For the 270M model, SFT+GRPO is better (16% P@8 vs GRPO's 5%), suggesting smaller models need the structured warm-start from SFT before RL can be effective. SFT alone achieves near-perfect format compliance in both sizes but consistently the lowest answer scores.

---

## Training Pipeline

```
GSM8K Dataset
      │
      ▼
01_dataset_formatting          Format questions + answers into
                               <start_of_thinking>...<end_of_thinking>
                               <start_of_solution>...<end_of_solution>
      │
      ├──────────────┬──────────────────────────┐
      ▼              ▼                          ▼
   SFT (100 steps)  GRPO (200–300 steps)   SFT → GRPO
   Format learning  Reward-based RL         Two-stage
      │              │                          │
      └──────────────┴──────────────────────────┘
                               │
                               ▼
                    08_model_evaluation
                    Pass@8 / Majority@8
                               │
                               ▼
                    09_plotting_results
                    Publication figures
```

---

## Repository Structure

```
LLM-Fine-Tuning-for-Reasoning-Task/
├── notebooks/
│   ├── 01_dataset_formatting.ipynb    # GSM8K dataset preparation
│   ├── 02_gemma3_270m_sft.ipynb       # 270M SFT training
│   ├── 03_gemma3_270m_grpo.ipynb      # 270M GRPO training
│   ├── 04_gemma3_270m_sft_grpo.ipynb  # 270M combined SFT+GRPO
│   ├── 05_gemma3_1b_sft.ipynb         # 1B SFT training
│   ├── 06_gemma3_1b_grpo.ipynb        # 1B GRPO training
│   ├── 07_gemma3_1b_sft_grpo.ipynb    # 1B combined SFT+GRPO
│   ├── 08_model_evaluation.ipynb      # Pass@8 / Majority@8 evaluation
│   ├── 09_plotting_results.ipynb      # Publication-quality figures
│   └── 10_tensorboard.ipynb           # Training curve visualization
├── gemma-3-270m-it/                   # Training artifacts (270M)
│   ├── SFT/figures/  stats.md         #   (weights excluded — see .gitignore)
│   ├── GRPO/figures/ stats.md
│   └── SFT_GRPO/figures/ stats.md
├── gemma-3-1b-it/                     # Training artifacts (1B)
│   ├── SFT/figures/  stats.md
│   ├── GRPO/figures/ stats.md
│   └── SFT_GRPO/figures/ stats.md
├── metrics-results/                   # Evaluation result logs
├── images/                              # Comparison figures
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Setup & Usage

### Prerequisites

- [Google Colab](https://colab.research.google.com/) with **A100 GPU** runtime (required for GRPO training)
- Google Drive mounted at `/content/drive` (all outputs are saved there)
- A [Hugging Face](https://huggingface.co/) account with access to [Gemma-3 models](https://huggingface.co/google/gemma-3-270m-it) (requires license acceptance)

### Installation

In each Colab notebook, install dependencies by running the first code cell. To install manually:

```bash
# Install Unsloth first (handles CUDA/torch compatibility)
pip install unsloth

# Then install remaining dependencies
pip install -r requirements.txt
```

### Run Order

Run notebooks in sequence. Training notebooks (02–07) are independent of each other and can be run selectively.

| Step | Notebook | Required? |
|------|----------|-----------|
| 1 | `01_dataset_formatting` | Yes — run before any training |
| 2 | `02_gemma3_270m_sft` | Optional |
| 3 | `03_gemma3_270m_grpo` | Optional |
| 4 | `04_gemma3_270m_sft_grpo` | Optional |
| 5 | `05_gemma3_1b_sft` | Optional |
| 6 | `06_gemma3_1b_grpo` | Optional |
| 7 | `07_gemma3_1b_sft_grpo` | Optional |
| 8 | `08_model_evaluation` | After any training notebook |
| 9 | `09_plotting_results` | After evaluation |
| 10 | `10_tensorboard` | Any time during/after training |

---

## Methodology

### Models

| Model | Parameters | Trainable (LoRA) | Source |
|-------|-----------|-----------------|--------|
| Gemma-3-270M-it | 270M | ~30M (10.2%) | `unsloth/gemma-3-270m-it` |
| Gemma-3-1B-it | 1.1B | ~104M (9.5%) | `unsloth/gemma-3-1b-it` |

### Reasoning Format

All models are trained to produce structured responses using custom tokens:

```
<start_of_thinking>
Step-by-step reasoning process...
<end_of_thinking>
<start_of_solution>
42
<end_of_solution>
```

### Training Hyperparameters

| Hyperparameter | SFT | GRPO |
|----------------|-----|------|
| Learning rate | 5e-5 | 2e-6 |
| Batch size | 8 | 8 |
| Gradient accumulation | 4 | 4 |
| Max steps | 100 | 200–300 |
| LoRA rank | 128 | 128 |
| LoRA alpha | 128 | 128 |
| Optimizer | adamw_8bit | adamw_8bit |
| Weight decay | 0.01 | 0.1 |
| Max grad norm | — | 0.1 |
| Generations per prompt | — | 8 |

### GRPO Reward Functions

| Reward | Value | Criterion |
|--------|-------|-----------|
| Format exact match | +3.0 | Response matches template exactly |
| Format tag (per tag) | ±0.5 | Each correct/missing format tag |
| Answer correctness | ±3.0 | Extracted answer matches ground truth |
| Number extraction | ±1.5 | Numeric answer can be extracted |

### Hardware & Training Time

| Run | GPU | Peak VRAM | Runtime |
|-----|-----|-----------|---------|
| 270M SFT | Tesla T4 | 6.0 GB (41%) | ~36 min |
| 270M GRPO | A100 40GB | 24.6 GB (62%) | ~3.1 hours |
| 1B SFT | A100 40GB | 8.2 GB (21%) | ~29 min |
| 1B GRPO | A100 40GB | 32.0 GB (81%) | ~3.6 hours |

---

## Dataset

**GSM8K** (Grade School Math 8K) — OpenAI's benchmark of 8,500 math word problems requiring multi-step arithmetic reasoning.

- Train split: 7,473 examples
- Test split: 1,319 examples (100 used for evaluation)
- Source: [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) on Hugging Face

---

## Citation

```bibtex
@mastersthesis{milojevic2025llm,
  author  = {Veljko Milojević},
  title   = {Reinforcement Learning Methods for Fine-tuning of Large Language Models},
  school  = {School of Electrical Engineering, University of Belgrade},
  year    = {2025},
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

Model weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
