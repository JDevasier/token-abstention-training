# Teaching Masked Diffusion Language Models to Say Nothing

Code for **Token Abstention Training (TAT)**. TAT fine-tunes a masked diffusion language model
(MDLM) to fill a fixed JSON template in place. Keys and punctuation stay fixed as visible context,
and every value is a run of `N` mask positions. The model learns to write the answer span
left-aligned in each run and to fill the unused positions with a dedicated `<|null|>` token. An
absent role becomes a run of all `<|null|>`, and the whole template can be decoded in one
denoising step.

## Released model

We release one checkpoint, the headline model from the paper: iLLaDA-8B-Instruct + TAT, seed 42,
trained at `N=10` with trailing `<|null|>` padding. It is a merged, standalone Hugging Face
checkpoint that includes the tokenizer with `<|null|>` registered.

- Model: `<HF_MODEL_ID>` (link added after review)
- Headline setting: one denoising step, `N=20` masks per slot, contiguous-span decoding
  (`--tokens-per-step all --constrain-to-span`).

```bash
python experiments/phase2_architecture/run_infill_fe.py \
    --model <HF_MODEL_ID> --data data/fsp/os_test.pkl \
    --key-set all --budget 20 --tokens-per-step all --limit 500 --seed 42 \
    --null-fix null_token --null-token "<|null|>" --constrain-to-span \
    --output outputs/tat_1step_n20_span.jsonl
```

Without `--constrain-to-span` the model decodes each slot greedily. Contiguous-span decoding
(Eq. 1 in the paper) picks the highest-scoring contiguous source span or the empty value from the
same forward pass.

## Setup

Python 3.10, one CUDA GPU (all paper runs used a single 80 GB H100).

```bash
conda create -n tat python=3.10 -y && conda activate tat
# install torch for your CUDA version (paper runs: torch 2.5.1+cu121)

# dllm provides MDLMSampler and the MDLM trainer. It is not on PyPI.
mkdir -p references
git clone https://github.com/ZHZisZZ/dllm references/dllm
git -C references/dllm submodule update --init --recursive
pip install -e references/dllm/lm-evaluation-harness --no-deps
pip install -e references/dllm      # pins transformers==4.57.0, datasets==4.2.0,
                                    # accelerate==1.11.0, peft==0.17.1
pip install "trl==0.19.1"           # imported by `import dllm`; this version keeps dllm's pins
pip install -e ".[eval,dev]"        # this package + xgrammar (AR constrained decoding)

python -m nltk.downloader framenet_v17   # frame definitions and role inventories
```

Baselines that need extra code:

```bash
git clone https://github.com/DreamLM/DreamOn references/DreamOn          # DreamOn baseline
git clone https://github.com/Eric2i/dLLM-CtrlGen references/dLLM-CtrlGen # S^3 baseline
```

DreamOn needs `trust_remote_code` and its own `transformers` pin, so a separate environment is
simplest for the DreamOn jobs.

Check the environment without a GPU:

```bash
python -m pytest -q
python experiments/phase2_architecture/run_infill_fe.py --data data/fsp/os_test.pkl --dry-run
python experiments/phase2_architecture/show_examples.py --data data/fsp/os_test.pkl
```

## Data

- **FrameNet 1.7** (`data/fsp/os_{train,dev,test}.pkl`, included). Open-SESAME splits as
  prepared by Devasier et al. (2025), derived from Berkeley FrameNet 1.7 (CC BY 3.0). See
  [data/README.md](data/README.md).
- **Arslan et al. (2020) factual-claim frames** (out of domain). Place the frame XML files from
  Zenodo record 3710507 in `data/ood_factcheck/zenodo_frames/` and the FrameNet-format annotation
  file at `references/claimlens/data/fsp/FactChecks.xml`, then run
  `python scripts/prepare_ood_factcheck.py`. It writes the cleaned splits and an audit summary to
  `data/ood_factcheck/`.
- **Cross-task transfer** (`data/null_transfer/`):

  ```bash
  mkdir -p data/null_transfer
  curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json \
      -o data/null_transfer/squad-dev-v2.0.json
  curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json \
      -o data/null_transfer/squad-train-v2.0.json
  curl -fL https://gen-arg-data.s3.us-east-2.amazonaws.com/wikievents/data/test.jsonl \
      -o data/null_transfer/wikievents-test.jsonl
  curl -fL https://gen-arg-data.s3.us-east-2.amazonaws.com/wikievents/data/train.jsonl \
      -o data/null_transfer/wikievents-train.jsonl
  curl -fL https://raw.githubusercontent.com/raspberryice/gen-arg/main/event_role_KAIROS.json \
      -o data/null_transfer/wikievents-roles.json
  ```

  For WDC-PAVE (Baumann et al., 2024), save the `wdc_with_all_attributes` test and train JSONL
  files from the official release as `data/null_transfer/wdc_pave-test.jsonl` and
  `data/null_transfer/wdc_pave-train.jsonl`.

## Reproducing the paper

Every experiment is a SLURM script in `jobs/`. Submit from the repository root
(`sbatch jobs/<name>.sh ...`). The scripts also run directly with `bash` and use `$PYTHON`
(default `python`). Checkpoints go to `experiments/*/output/`, predictions to `outputs/`, and logs
to `jobs/logs/`. Seeds are 42, 43 and 44 throughout.

### Training

| Model | Command (run once per seed) |
|---|---|
| **TAT, iLLaDA-8B** (headline) | `jobs/train_eval_null_seed.sh illada_null_trail GSAI-ML/iLLaDA-8B-Instruct 0.0 SEED` |
| TAT, LLaDA-8B | `jobs/train_eval_null_seed.sh llada_null_trail GSAI-ML/LLaDA-8B-Instruct 0.0 SEED` |
| 25% interior padding, iLLaDA / LLaDA | `jobs/train_eval_null_seed.sh {illada,llada}_null_int25 <model> 0.25 SEED` |
| EOS SFT | `jobs/train_eval_eos_seed.sh SEED` |
| Unquoted SFT / capacity-matched | `jobs/train_eval_unquoted_seed.sh SEED`, `jobs/train_eval_unquoted_capacity.sh` (array 0–2) |
| Full-Sequence SFT | `jobs/train_eval_fullseq_seed.sh SEED` |
| Non-infilling MDLM SFT | `jobs/train_eval_noinfill_seed.sh SEED` |
| DreamOn SFT | `jobs/train_eval_dreamon_seed.sh SEED` (seed 42: `jobs/train_dreamon.sh`) |
| Qwen2.5-7B AR SFT | `jobs/train_eval_ar_qwen_seed.sh SEED` |
| Reverse transfer (no FrameNet) | `jobs/train_eval_reverse_wdc_pave.sh`, `jobs/train_eval_reverse_transfer.sh` |

Each training job also runs the standard evaluations for its checkpoint.

### Evaluation, by paper table

| Result | Jobs |
|---|---|
| Table 1, zero-shot baselines | `zs_illada.sh`, `zs_llada.sh`, `zs_dreamon.sh`, `eval_dreamon_n500.sh`, `eval_zs_gold_b10.sh`, `eval_zs_prior_unquoted.sh`, `eval_s3_none.sh`, `eval_s3_llada15.sh`, `eval_span_constrained_1step.sh` |
| Table 2 and Figure 1, fine-tuned results and speed | `eval_b20_sweep_seed.sh {tat,tat_span,fullseq} SEED`, `eval_span_constrained_1step.sh`, `eval_span_constrained_8step.sh`, `eval_dreamon_ft.sh`, `bench_ar_scale.sh SIZE` |
| Table 3, ablations | training jobs above; `eval_ft_constrained_rerun.sh` |
| Table 4, out of domain | `eval_ood_tat_illada.sh`, `eval_ood_8step.sh`, `eval_ood_controls_a.sh`, `eval_ood_controls_b.sh`, `eval_ood_llada.sh`, `eval_ood_ar_qwen.sh`, `eval_ood_did_tat.sh`, `eval_ood_did_int25.sh` |
| Table 5, cross-task transfer | `eval_null_transfer.sh`, `eval_null_transfer_fullseq.sh`, `eval_wdc_pave_transfer.sh`, `eval_ar_transfer.sh`, `eval_ar_wdc_pave.sh`, `eval_s3_transfer.sh`, `eval_s3_wdc_pave.sh` |
| Table 8, gold-role and oracle-length controls | `eval_tat_gold_oracle.sh`, `eval_zs_gold_oracle_constrained.sh`, `eval_sft_gold_oracle_controls.sh` |
| Table 11, structural adherence | `eval_structure_adherence.sh`, `eval_ar_structure.sh` |
| Appendix diagnostics | `eval_dreamon_diag.sh` (DreamOn trajectories), `eval_tat_b40_1step.sh` (N=40), `eval_tat_full_test.sh` and `eval_tat_full_test_span.sh` (full 6,223-example test set) |

### Analysis

```bash
python scripts/analyze_results.py           # FrameNet metrics, CIs, paired bootstrap tests
python scripts/analyze_ood_factcheck.py     # out-of-domain tables
python scripts/analyze_null_transfer.py     # cross-task transfer metrics
python scripts/analyze_structure_adherence.py --include-constrained-ar
python scripts/compute_flops.py             # analytical forward-pass FLOPs
python scripts/make_figures.py              # paper figures
```

All confidence intervals and paired tests use 10,000 bootstrap resamples clustered by sentence
(FrameNet), article (SQuAD 2.0), document (WikiEvents) or product cluster (WDC-PAVE).

## Repository layout

```
src/span_diffusion/   templates and reconstruction, constrained infilling, data, scoring
experiments/          training and evaluation entry points (FrameNet runner: phase2_architecture/run_infill_fe.py)
scripts/              transfer and S^3 evaluation, OOD preparation, analysis, figures
jobs/                 SLURM scripts for every paper experiment
tests/                CPU-only unit tests
data/fsp/             FrameNet 1.7 splits
```

## Citation

```bibtex
@article{tat2026,
  title  = {Teaching Masked Diffusion Language Models to Say Nothing},
  author = {Anonymous},
  year   = {2026}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). The released model inherits the license of its base model,
iLLaDA-8B-Instruct. The FrameNet-derived data is CC BY 3.0.
