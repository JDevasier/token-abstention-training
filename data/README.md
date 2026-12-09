# Data

## `fsp/`: FrameNet 1.7 splits (included)

The Open-SESAME FrameNet 1.7 full-text splits used for training and evaluation, as prepared by
Devasier et al. (*Can LLMs Extract Frame-Semantic Arguments?*, EMNLP 2025):

```
fsp/os_train.pkl
fsp/os_dev.pkl
fsp/os_test.pkl
```

Each file is a pickled pandas DataFrame with columns
`['target', 'text', 'tokens', 'lu', 'frame', 'fe']` (see `src/span_diffusion/data.py`).

**License:** derived from Berkeley FrameNet 1.7 (Baker, Fillmore and Lowe, 1998), released
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

Frame definitions and role inventories come from `nltk.corpus.framenet`
(`python -m nltk.downloader framenet_v17`), not from files here.

## Downloaded at run time

See the README's Data section for the out-of-domain factual-claim frames
(`data/ood_factcheck/`) and the cross-task transfer sets (`data/null_transfer/`).
