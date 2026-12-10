# Colab demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JDevasier/token-abstention-training/blob/main/notebooks/tat_demo.ipynb)

[`tat_demo.ipynb`](tat_demo.ipynb) walks through the problem and the fix with
the real models, one forward pass at a time:

1. The base model writing freely: no JSON in 256 tokens, and one step collapses into repetition.
2. The base model filling a JSON template: valid JSON, but every field is filled.
3. The TAT model on the same template: absent fields come back empty, in one step.
4. The TAT model, trained only on FrameNet, applied zero-shot to SQuAD 2.0, WikiEvents and
   WDC-PAVE examples.

**To run it:** download
[`tat_demo.ipynb`](https://anonymous.4open.science/api/repo/token-abstention-training-3925/file/notebooks/tat_demo.ipynb),
open [colab.research.google.com](https://colab.research.google.com), choose *File → Upload
notebook*, then *Runtime → Change runtime type → GPU*. (The badge above opens it directly once the
repository is public.) On the free T4 the models load in 8-bit; on GPUs with 20 GB or more (Colab
Pro) they load in bf16, exactly as evaluated.

To change the notebook, edit `build_notebook.py` and regenerate it:

```bash
python notebooks/build_notebook.py
```
