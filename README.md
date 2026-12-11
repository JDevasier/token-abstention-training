# Teaching Masked Diffusion Language Models to Say Nothing

[![arXiv](https://img.shields.io/badge/arXiv-2612.16095-b31b1b.svg)](https://arxiv.org/abs/2612.16095)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-iLLaDA--8B--Instruct--TAT-yellow)](https://huggingface.co/anon-2027-tat/iLLaDA-8B-Instruct-TAT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JDevasier/token-abstention-training/blob/main/notebooks/tat_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)

Masked diffusion language models (MDLMs) must fill every supplied mask position, even when the
target text does not require every position to be filled. Without the ability to abstain from
filling unnecessary positions, MDLMs fail almost completely at structured template infilling.
Recent work addresses variable-length generation via special `<expand>` and `<delete>` tokens to
resize the sequence, but dynamic resizing requires sequential edits and struggles when many sparse
slots must be filled simultaneously. To address this, we keep the template fixed and introduce
**Token Abstention Training (TAT)**, which teaches MDLMs to fill unused mask positions with a
dedicated null token (`<|null|>`). TAT achieves 100% schema compliance while filling entire
templates in a single diffusion step, approaching a size-equivalent autoregressive model at 3.8×
the throughput. Out-of-domain and cross-task transfer experiments demonstrate that TAT generalizes
abstention capabilities across tasks and MDLMs.

**Paper:** [arXiv:2612.16095](https://arxiv.org/abs/2612.16095)

**Model:** `anon-2027-tat/iLLaDA-8B-Instruct-TAT`
([Hugging Face](https://huggingface.co/anon-2027-tat/iLLaDA-8B-Instruct-TAT))

## In this repository

- **Try the model:** a Colab notebook that shows the problem and the fix. See
  [notebooks/README.md](notebooks/README.md).
- **Reproduce the paper:** setup, data, training, evaluation and analysis. See
  [experiments/README.md](experiments/README.md).

Code is MIT licensed (see [LICENSE](LICENSE)). The model inherits the license of its base model,
iLLaDA-8B-Instruct. The FrameNet-derived data is CC BY 3.0.
