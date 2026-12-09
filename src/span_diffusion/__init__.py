"""span-diffusion: semantic span annotation via JSON infilling with diffusion LMs.

Modules:
    data        - load Devasier et al. os_*.pkl FSP splits into Example objects
    framenet    - frame-element inventory + prompt description block (nltk / CSV)
    templates   - JSON masked-skeleton construction and filled-output reconstruction
    evaluate    - frame-element PRF (exact/partial), validity and hallucination rates

Infilling itself is done by the `dllm` library's MDLMSampler.infill; the experiment
runners live under experiments/ (see experiments/phase2_architecture/).
"""

__version__ = "0.1.0"
