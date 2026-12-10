"""Generate notebooks/tat_demo.ipynb, a self-contained Colab walkthrough of TAT.

    python notebooks/build_notebook.py                      # write the notebook
    python notebooks/build_notebook.py --emit-script out.py  # all code cells as one script
                                                             # (for testing; skips pip installs)
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

CELLS = []


def md(src):
    CELLS.append(("markdown", src.strip("\n")))


def code(src):
    CELLS.append(("code", src.strip("\n")))


# ---------------------------------------------------------------------------------------------
md(r"""
# Teaching Masked Diffusion Language Models to Say Nothing

This notebook walks through the problem and the fix from the paper, using real models:

1. **Without a template**, a masked diffusion language model (MDLM) asked for JSON may not
   produce it at all, and one parallel step collapses into repetition.
2. **With template infilling**, the JSON keys are fixed and only the values are masked, so the
   output is always valid JSON. But the model has to fill every mask, so it writes something for
   every field, including fields the text never mentions.
3. **With Token Abstention Training (TAT)**, the model fills unused positions with a learned
   `<|null|>` token. A field whose answer is absent comes back empty, and the whole template is
   filled in **one forward pass**.
4. **The same TAT model, trained only on FrameNet**, applied zero-shot to extractive QA
   (SQuAD 2.0), event arguments (WikiEvents) and product attributes (WDC-PAVE).

**Runtime:** choose *Runtime → Change runtime type → GPU*. Parts 1 and 2 load two 8B models one
after the other.
- On a GPU with 20 GB or more (Colab Pro L4 or A100), models load in bf16, exactly as evaluated
  in the paper.
- On the free T4 (16 GB), the bf16 weights do not fit, so models load in 8-bit. Outputs can
  differ slightly from the evaluated model.

The first load downloads about 16 GB per model.
""")

md("## Setup")

code(r"""
!pip install -q "transformers==4.57.0" "accelerate>=1.0" bitsandbytes nltk
""")

code(r"""
TAT_MODEL = "anon-2027-tat/iLLaDA-8B-Instruct-TAT"               # the released TAT checkpoint
BASE_MODEL = "GSAI-ML/iLLaDA-8B-Instruct"  # the model TAT was trained from
N = 20                                     # mask positions per field (the paper's headline setting)
""")

code(r'''
import gc
import json
import re
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

NULL_TOKEN = "<|null|>"


def load(model_id):
    """Load an iLLaDA checkpoint: bf16 on GPUs with >= 20 GB, else 8-bit."""
    assert torch.cuda.is_available(), "No GPU: choose Runtime > Change runtime type > GPU."
    gpu = torch.cuda.get_device_properties(0)
    eight_bit = gpu.total_memory / 1e9 < 20
    kwargs = dict(trust_remote_code=True, device_map={"": 0}, low_cpu_mem_usage=True)
    if eight_bit:
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_8bit=True), dtype=torch.float16)
    else:
        kwargs.update(dtype=torch.bfloat16)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.mask_token is None:  # the base iLLaDA tokenizer does not declare its mask token
        tokenizer.add_special_tokens({"mask_token": "<[MASK]>"})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()
    print(f"Loaded {model_id} on {gpu.name} as {'8-bit' if eight_bit else 'bf16'} "
          f"in {time.time() - t0:.0f}s")
    return model, tokenizer


def free_gpu():
    """Release cached GPU memory after `del model` (call both at the top level of a cell)."""
    gc.collect()
    torch.cuda.empty_cache()


def _sync():
    torch.cuda.synchronize()


# ---------- prompts (identical to the paper's evaluation code) ----------

FRAMENET_PROMPT = """### Task:
You are given a sentence and a frame with its associated frame elements and sometimes examples. Your task is to label the frame elements in the sentence using JSON. Keys should only be one of the defined frame elements. Do not make up your own frame elements, and do not remove or change the input in any way. Identify the frame elements based on the highlighted target word.

### Frame Information:
{frame_info}

### Notes:
- Return the tagged sentence in a ```json ``` block.
- The keys in the JSON object should be the frame elements, and the values should be the exact text spans from the sentence that correspond to those frame elements.
- Texts must not overlap.
- Do not add any other frame elements (json keys) to the output.

### Input:
{input_sentence}
"""


def _clean(text):
    """Strip FrameNet definition markup."""
    text = text.replace("\u200b", "")
    for a, b in (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        text = text.replace(a, b)
    text = re.sub(r"<ex>.*?</ex>", "", text, flags=re.DOTALL)
    text = re.sub(r"<ex>.*", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(text.split())


def frame_info_block(name, definition, elements):
    """elements: list of (role, core type, definition)."""
    lines = [f"Frame Name: {name}", f"Frame Definition: {definition}", "", "Frame Elements:"]
    lines += [f"{role} ({core}): {d}" for role, core, d in elements]
    return "\n".join(lines)


def framenet_task(frame_name, sentence):
    """FrameNet 1.7 task. `sentence` marks the target word with **, e.g. 'I **bought** it .'"""
    from nltk.corpus import framenet as fn

    frame = fn.frame_by_name(frame_name)
    elements = sorted(
        ((r, getattr(fe, "coreType", "Unknown"), _clean(getattr(fe, "definition", "") or ""))
         for r, fe in frame.FE.items()),
        key=lambda e: (e[1] != "Core", e[0]),
    )
    info = frame_info_block(frame_name, _clean(frame.definition), elements)
    prompt = FRAMENET_PROMPT.format(frame_info=info, input_sentence=sentence)
    return prompt, sorted(e[0] for e in elements), sentence.replace("**", "")


def squad_task(passage, question):
    prompt = ('Answer the question using an exact text span from the passage. '
              'Leave the "answer" value empty if the passage does not support an answer. '
              'Return the result in a JSON code block.\n\n'
              f"Passage:\n{passage}\n\nQuestion: {question}")
    return prompt, ["answer"], passage


def wikievents_task(doc, event, roles):
    tokens = doc["tokens"]
    start, end = event["trigger"]["start"], event["trigger"]["end"]
    marked = " ".join([*tokens[:start], "[TRIGGER]", *tokens[start:end], "[/TRIGGER]", *tokens[end:]])
    roles = sorted(set(roles))
    prompt = ("Fill the listed roles for the event at the marked trigger. "
              "Use exact text spans from the document. If more than one span fills a role, "
              "give one. Leave a role empty when the document does not provide a filler. "
              "Return the result in a JSON code block.\n\n"
              f"Event type: {event['event_type']}\nRoles: {', '.join(roles)}\n\nDocument:\n{marked}")
    return prompt, roles, " ".join(tokens)


def wdc_pave_task(category, title, description, attributes):
    source = f"Title: {title}\nDescription: {description}" if description else f"Title: {title}"
    attributes = sorted(attributes)
    prompt = ("Extract the listed attributes for this product using exact text spans from the product text. "
              "If more than one span fills an attribute, give one. "
              "Leave an attribute empty when the product text does not provide a value. "
              "Return the result in a JSON code block.\n\n"
              f"Category: {category}\nAttributes: {', '.join(attributes)}\n\nProduct:\n{source}")
    return prompt, attributes, source


def schema_task(schema, text):
    """Your own extraction schema: {field: description} (description may be "")."""
    fields = "
".join(f"- {k}: {d}" if d else f"- {k}" for k, d in schema.items())
    prompt = ("Extract the listed fields from the text using exact text spans from the text. "
              "If more than one span fills a field, give one. "
              "Leave a field empty when the text does not provide a value. "
              "Return the result in a JSON code block.

"
              f"Fields:
{fields}

Text:
{text}")
    return prompt, list(schema), text


# ---------- decoding ----------

def chat_ids(tokenizer, prompt, answer=None):
    messages = [{"role": "user", "content": prompt}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=answer is None,
                                             tokenize=False)
    return tokenizer(rendered, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def generate_free(model, tokenizer, prompt, length=256, steps=1):
    """Plain MDLM generation with no template: `length` masks after the prompt, unmasked over
    `steps` parallel steps, most confident positions first."""
    mask_id = tokenizer.mask_token_id
    prefix = chat_ids(tokenizer, prompt)
    x = torch.tensor([prefix + [mask_id] * length], device=model.device)
    per_step = [length // steps + (1 if s < length % steps else 0) for s in range(steps)]
    _sync(); t0 = time.time()
    for k in per_step:
        logits = model(x, attention_mask=torch.ones_like(x)).logits[0]
        masked = x[0] == mask_id
        probs = F.softmax(logits.float(), dim=-1)
        conf, pred = probs.max(dim=-1)
        conf[~masked] = -1.0
        chosen = conf.topk(k).indices
        x[0, chosen] = pred[chosen]
    _sync()
    out = x[0, len(prefix):].tolist()
    if tokenizer.eos_token_id in out:
        out = out[:out.index(tokenizer.eos_token_id)]
    return tokenizer.decode(out, skip_special_tokens=True), time.time() - t0


def parse_json(text):
    blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    candidate = blocks[-1] if blocks else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def template_ids(tokenizer, prompt, keys, n):
    mask = tokenizer.mask_token
    body = "{" + ", ".join(f'{json.dumps(k)}: "{mask * n}"' for k in keys) + "}"
    ids = chat_ids(tokenizer, prompt, f"```json\n{body}\n```")
    assert ids.count(tokenizer.mask_token_id) == n * len(keys), "mask token was split"
    return ids


def span_candidates(tokenizer, source, n, forbidden, fine=False):
    """Every contiguous span of the source that fits in n tokens.

    fine=False: spans of whitespace-separated words (the paper's setting; its data is pre-tokenized).
    fine=True:  spans may also start or end at punctuation, for raw text ("Texas." -> "Texas").
    """
    if fine:
        bounds = [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", source)]
        text = lambda i, j: source[bounds[i][0]:bounds[j - 1][1]]
    else:
        words = source.split()
        bounds = words
        text = lambda i, j: " ".join(words[i:j])
    seen = set()
    for i in range(len(bounds)):
        for j in range(i + 1, len(bounds) + 1):
            toks = tuple(tokenizer.encode(text(i, j), add_special_tokens=False))
            if toks and len(toks) <= n:
                if forbidden.isdisjoint(toks):
                    seen.add(toks)
            elif len(toks) > n + 2:
                break
    return sorted(seen, key=lambda t: (len(t), t))


def read_slot(tokenizer, ids, null_id):
    """A slot's value: its tokens up to the first end/pad/mask token, skipping <|null|>."""
    stop = {tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.mask_token_id}
    out = []
    for t in ids:
        if t == null_id:
            continue
        if t in stop:
            break
        out.append(t)
    return tokenizer.decode(out, skip_special_tokens=True).strip()


def show_slot(tokenizer, ids, null_id):
    """Raw slot contents with runs of <|null|> compressed, e.g. '"a soda" ⟨null⟩×18'."""
    parts, text, run = [], [], 0
    for t in ids + [None]:
        if t is not None and t == null_id:
            if text:
                parts.append(json.dumps(tokenizer.decode(text), ensure_ascii=False))
                text = []
            run += 1
            continue
        if run:
            parts.append(f"⟨null⟩×{run}" if run > 1 else "⟨null⟩")
            run = 0
        if t is not None:
            text.append(t)
    if text:
        parts.append(json.dumps(tokenizer.decode(text), ensure_ascii=False))
    return " ".join(parts)


@torch.no_grad()
def infill(model, tokenizer, task, n=N, decoding="span", fine_spans=False):
    """Fill the JSON template in ONE forward pass.

    decoding="greedy": most likely token at every mask position.
    decoding="span":   per field, the highest-scoring contiguous source span or the empty value
                       (the paper's contiguous-span decoding; needs a model with <|null|>).
    fine_spans=True lets spans start or end at punctuation (use for raw, untokenized text).
    Returns (prediction dict, raw slot strings, seconds).
    """
    prompt, keys, source = task
    null_id = tokenizer.convert_tokens_to_ids(NULL_TOKEN)
    if null_id is None or null_id == tokenizer.unk_token_id:
        null_id = None
        assert decoding == "greedy", "span decoding needs a model trained with <|null|>"
    ids = template_ids(tokenizer, prompt, keys, n)
    x = torch.tensor([ids], device=model.device)
    _sync(); t0 = time.time()
    logits = model(x, attention_mask=torch.ones_like(x)).logits[0]
    _sync(); seconds = time.time() - t0
    positions = [i for i, t in enumerate(ids) if t == tokenizer.mask_token_id]
    if decoding == "span":
        forbidden = {tokenizer.mask_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, null_id}
        cands = span_candidates(tokenizer, source, n, forbidden, fine=fine_spans)
        rows = [[null_id] * n] + [list(c) + [null_id] * (n - len(c)) for c in cands]
        cand_mat = torch.tensor(rows, device=model.device)
        arange = torch.arange(n, device=model.device)
    pred, raw = {}, {}
    for k, key in enumerate(keys):
        slot_logits = logits[positions[k * n:(k + 1) * n]]
        if decoding == "span":
            logp = F.log_softmax(slot_logits.float(), dim=-1)
            slot = cand_mat[int(logp[arange, cand_mat].sum(-1).argmax())].tolist()
        else:
            slot = slot_logits.argmax(-1).tolist()
        raw[key] = show_slot(tokenizer, slot, null_id)
        value = read_slot(tokenizer, slot, null_id)
        if value:
            pred[key] = value
    return pred, raw, seconds


def report(pred, raw, seconds, gold=None, max_chars=110):
    """Print each field's raw slot and value; with gold, mark each field right or wrong."""
    print(f"one forward pass: {seconds * 1000:.0f} ms\n")
    width = max(len(k) for k in raw)
    right = 0
    for key, slots in raw.items():
        line = f"{key:<{width}}  {slots}"
        if len(line) > max_chars:
            line = line[:max_chars - 1] + "…"
        if gold is not None:
            want = gold.get(key, "")
            ok = pred.get(key, "") in want if isinstance(want, list) and want else pred.get(key, "") == (want or "")
            right += ok
            line += "   ✓" if ok else f"   ✗ gold: {(want[0] if isinstance(want, list) else want) or 'empty'!r}"
        print(line)
    if gold is not None:
        print(f"\n{right}/{len(raw)} fields correct")
    print("JSON:", json.dumps(pred, ensure_ascii=False))
''')

code(r"""
import nltk
nltk.download("framenet_v17", quiet=True)

# A FrameNet 1.7 test sentence. "give" evokes the Giving frame. Only Theme, Recipient and
# Time are expressed; every other role of the frame should stay empty.
EXAMPLE = framenet_task("Giving", "Use the enclosed card and **give** a generous gift to Goodwill today !")
EXAMPLE_GOLD = {"Theme": "a generous gift", "Recipient": "to Goodwill", "Time": "today"}
print(f"{len(EXAMPLE[1])} roles in the template:", ", ".join(EXAMPLE[1]))
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## Part 1: the base model, without TAT

We start with the off-the-shelf model, iLLaDA-8B-Instruct. Run the cells in order; Part 2
unloads this model before loading the TAT model.
""")

code(r"""
model, tok = load(BASE_MODEL)
""")

md(r"""
### 1a. Free generation: no JSON at all

Without a template, the model must write the whole answer, keys and punctuation included, into a
run of 256 masks. iLLaDA-8B-Instruct is a reasoning model, so it starts with a `<think>` block.
In **one step** every position is decided at once and independently, and the output collapses
into repetition. With 32 steps it writes more coherent reasoning, but still never reaches a JSON
block within 256 tokens. Getting usable JSON this way needs a longer canvas, more steps, or
fine-tuning, and each step is another full forward pass.
""")

code(r"""
prompt = EXAMPLE[0]
for steps in (1, 32):
    text, sec = generate_free(model, tok, prompt, length=256, steps=steps)
    parsed = parse_json(text)
    print(f"--- {steps} step(s), {sec:.1f}s, valid JSON: {parsed is not None}")
    print(text.strip()[:600])
    print()
""")

md(r"""
### 1b. Template infilling: valid JSON, but every field gets filled

Now the keys and punctuation are fixed, and each field's value is a run of `N` masks. The output
is valid JSON by construction, in one step. But a masked diffusion model must put a token at every
mask, and this model has no way to say "nothing here". It fills every role of the frame, even
the ones the sentence does not express.
""")

code(r"""
pred, raw, sec = infill(model, tok, EXAMPLE, n=N, decoding="greedy")
report(pred, raw, sec, gold=EXAMPLE_GOLD)
""")

code(r"""
del model  # free the base model before loading the TAT model
free_gpu()
print(f"GPU memory still allocated: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## Part 2: the same template with TAT

TAT fine-tunes the model so that each field's span is written at the start of its mask run and
every remaining position becomes `<|null|>`. An absent role is a run of all `<|null|>`, which
reads as empty. In the raw slots below, `⟨null⟩×17` means seventeen `<|null|>` tokens.

Two decoders read the same single forward pass:
- `greedy` takes the most likely token at each position.
- `span` (contiguous-span decoding, used for the paper's headline numbers) picks, per field, the
  highest-scoring contiguous span of the input or the empty value.
""")

code(r"""
model, tok = load(TAT_MODEL)
""")

code(r"""
for decoding in ("greedy", "span"):
    print(f"===== decoding = {decoding}")
    pred, raw, sec = infill(model, tok, EXAMPLE, n=N, decoding=decoding)
    report(pred, raw, sec, gold=EXAMPLE_GOLD)
    print()
""")

md(r"""
### More FrameNet sentences

Each template contains every role of the frame. The target word that evokes the frame is marked
with `**`.
""")

code(r"""
FRAMENET_EXAMPLES = [
    ("Motion", "`` I was sad when I could n't **go** to the snack bar to buy a soda .",
     {"Theme": "I", "Goal": "to the snack bar", "Purpose": "to buy a soda"}),
    ("Commerce_buy", "Now I can **buy** a soda and spend money .",
     {"Time": "Now", "Buyer": "I", "Goods": "a soda"}),
]
for frame, sentence, gold in FRAMENET_EXAMPLES:
    task = framenet_task(frame, sentence)
    print(f"===== {frame}: {sentence}  ({len(task[1])} roles)")
    report(*infill(model, tok, task, n=N, decoding="span"), gold=gold)
    print()
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## Part 3: other extraction tasks, zero-shot

The TAT model was trained only on FrameNet. Here it fills templates for three other tasks it never
saw, using each task's own instructions. The paper reports these results in full (Table 5),
including where a zero-shot autoregressive model does better. These examples were chosen to
illustrate the behavior; they are not a random sample.

### SQuAD 2.0: answer or abstain

Two questions about the same Wikipedia passage (SQuAD 2.0, CC BY-SA 4.0). The second question
cannot be answered from the passage, so the right output is an empty answer.
""")

code(r"""
PASSAGE = ("In England, the period of Norman architecture immediately succeeds that of the "
           "Anglo-Saxon and precedes the Early Gothic. In southern Italy, the Normans incorporated "
           "elements of Islamic, Lombard, and Byzantine building techniques into their own, "
           "initiating a unique style known as Norman-Arab architecture within the Kingdom of Sicily.")
for question, gold in (("What architecture type came before Norman in England?", ["Anglo-Saxon"]),
                       ("What precedes the period of Anglo-Saxon architecture?", [])):
    print(f"===== {question}")
    report(*infill(model, tok, squad_task(PASSAGE, question), n=N, decoding="span"),
           gold={"answer": gold})
    print()
""")

md(r"""
### WikiEvents: event arguments in a long document

An injury event in a news-style document. The trigger is marked `[TRIGGER] … [/TRIGGER]`; the
template has every role of the event type. This cell downloads the WikiEvents test split and its
role ontology (about 3 MB).
""")

code(r"""
import urllib.request

def fetch(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode("utf-8")

docs = [json.loads(line) for line in
        fetch("https://gen-arg-data.s3.us-east-2.amazonaws.com/wikievents/data/test.jsonl").splitlines()]
ontology = json.loads(fetch("https://raw.githubusercontent.com/raspberryice/gen-arg/main/event_role_KAIROS.json"))

doc = next(d for d in docs if d["doc_id"] == "suicide_ied_100")
event = next(e for e in doc["event_mentions"] if e["id"] == "suicide_ied_100-E26")
task = wikievents_task(doc, event, ontology[event["event_type"]]["roles"])
trigger = event["trigger"]["start"]
print(f"Event type: {event['event_type']}")
print("Context: …", " ".join(doc["tokens"][trigger - 12:trigger + 4]), "…\n")
report(*infill(model, tok, task, n=N, decoding="span"),
       gold={"BodyPart": [], "Injurer": [], "Instrument": [], "MedicalCondition": [],
             "Place": [], "Victim": ["38"]})
""")

md(r"""
### WDC-PAVE: product attributes

A product listing from WDC-PAVE with 15 candidate attributes for its category. Only four appear
in the text.
""")

code(r"""
task = wdc_pave_task(
    category="Computers And Accessories",
    title="Null 374303-B21 HP DVD-ROM drive - IDE",
    description="Description: DVD-ROM Drive - IDE Option Part# 374303-B21",
    attributes=["Bus Speed", "Cache", "Capacity", "Clock Speed", "Generation", "Interface",
                "Manufacturer", "Part Number", "Ports", "Processor Core", "Processor Quantity",
                "Processor Type", "Product Type", "Rotational Speed", "Thermal Design Power"],
)
gold = {k: [] for k in task[1]}
gold.update({"Interface": ["IDE"], "Manufacturer": ["HP"], "Part Number": ["374303-B21"],
             "Product Type": ["DVD-ROM drive", "DVD-ROM Drive"]})
report(*infill(model, tok, task, n=N, decoding="span"), gold=gold)
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## Part 4: try your own schema

Write any schema as a Python dict of `{field: description}` (a description can be `""`), and any
text. The model fills every field in one forward pass, leaving a field empty when the text does
not contain it. The fields appear in the JSON in the order you write them.

Keep in mind:
- The TAT model was trained only on FrameNet, so this is zero-shot. The paper finds transfer works
  but is weaker than in-domain, so expect some misses.
- Each value is an exact span of the text, at most `N` = 20 tokens long.
""")

code(r"""
SCHEMA = {
    "company":       "the organization that is hiring",
    "job_title":     "the position being filled",
    "location":      "where the job is based",
    "salary":        "how much the job pays",
    "start_date":    "when the job starts",
    "contact_email": "where to send an application",
}
TEXT = ("Acme Robotics is hiring a senior firmware engineer in Austin, Texas. "
        "The role pays $150,000 a year. Send your resume to jobs@acme-robotics.com.")

report(*infill(model, tok, schema_task(SCHEMA, TEXT), n=N, decoding="span", fine_spans=True))
""")


def notebook():
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-script", help="write all code cells (minus pip installs) as a script")
    args = ap.parse_args()
    if args.emit_script:
        parts = [src for kind, src in CELLS if kind == "code" and not src.startswith("!")]
        Path(args.emit_script).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        print(f"wrote {args.emit_script}")
    else:
        out = HERE / "tat_demo.ipynb"
        out.write_text(json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")
