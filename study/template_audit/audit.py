"""Chat-template audit: does the prompt a widely used open VLM sees for a fixed message depend on run-time state?

For each model, fetch only the template-bearing files from the Hugging Face hub (anonymous, no token, no weights):
tokenizer_config.json, chat_template.json, chat_template.jinja, processor_config.json, preprocessor_config.json.
Every chat template found is rendered with transformers' own renderer (sandboxed jinja, as apply_chat_template does)
for one fixed user message (an image and "What is in this image?", generation prompt on) three times: with the clock
set to 2025-01-15 10:00, again at 2025-01-15 10:00 (detects random elements), and at 2026-07-04 22:30 (detects dates).
strftime_now is transformers' clock hook; it is patched by replacing the module's datetime. A template that only
accepts string content is rendered with the image placeholder of the model family instead.

Two more renders per clock: question only (no image) and image + question after an own system turn, because some
templates write the date only in one of these cases. Mistral repos also ship SYSTEM_PROMPT.txt, which the model card
tells users to load with {today}/{yesterday} filled in; it is fetched and reported as its own source.

Columns: model, repo, source file, injects_date (rendered prompt changes with the clock), random (changes between two
renders at the same time), default_system (a system turn appears although the message has none), system_text,
hardcoded_date (a literal date in the template text), uses_strftime, rendered prompt (first clock).

  PYTHONPATH=. python study/template_audit/audit.py   # -> runs/RQ1/analysis/template_audit.csv
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import transformers.utils.chat_template_utils as ctu

CACHE = Path("runs/RQ1/template_audit")      # downloaded config files (data only, never executed)
OUT = Path("runs/RQ1/analysis/template_audit.csv")
FILES = ("tokenizer_config.json", "chat_template.json", "chat_template.jinja", "processor_config.json",
         "preprocessor_config.json")
SYSTEM_FILE = "SYSTEM_PROMPT.txt"   # Mistral repos: system prompt the model card tells users to load and fill in
UA = {"User-Agent": "template-audit/0.1"}
# family -> candidate repos (first accessible one is used; gated originals fall back to public mirrors of the same files)
MODELS = {
    "Qwen2.5-VL-7B": ["Qwen/Qwen2.5-VL-7B-Instruct"],
    "Qwen3-VL-8B": ["Qwen/Qwen3-VL-8B-Instruct"],
    "Qwen3.5-4B": ["Qwen/Qwen3.5-4B"],
    "InternVL3-8B": ["OpenGVLab/InternVL3-8B-hf", "OpenGVLab/InternVL3-8B"],
    "InternVL3.5-4B": ["OpenGVLab/InternVL3_5-4B-HF"],
    "Ministral-3-3B": ["mistralai/Ministral-3-3B-Instruct-2512"],
    "Mistral-Small-3.1-24B": ["mistralai/Mistral-Small-3.1-24B-Instruct-2503"],
    "Mistral-Small-3.2-24B": ["mistralai/Mistral-Small-3.2-24B-Instruct-2506"],
    "Pixtral-12B": ["mistral-community/pixtral-12b", "mistralai/Pixtral-12B-2409"],
    "Gemma-3-4B": ["google/gemma-3-4b-it", "unsloth/gemma-3-4b-it"],
    "Llama-3.2-11B-Vision": ["meta-llama/Llama-3.2-11B-Vision-Instruct", "unsloth/Llama-3.2-11B-Vision-Instruct"],
    "LLaVA-OneVision-7B": ["llava-hf/llava-onevision-qwen2-7b-ov-hf"],
    "Phi-4-multimodal": ["microsoft/Phi-4-multimodal-instruct"],
    "SmolVLM2-2.2B": ["HuggingFaceTB/SmolVLM2-2.2B-Instruct"],
    "Idefics3-8B": ["HuggingFaceM4/Idefics3-8B-Llama3"],
    "GLM-4.1V-9B-Thinking": ["zai-org/GLM-4.1V-9B-Thinking", "THUDM/GLM-4.1V-9B-Thinking"],
    "GLM-4.5V": ["zai-org/GLM-4.5V"],
    "MiniCPM-V-4.5": ["openbmb/MiniCPM-V-4_5"],
    "Molmo-7B-D": ["allenai/Molmo-7B-D-0924"],
}
QUESTION = "What is in this image?"
PLACEHOLDER = {"Phi-4-multimodal": "<|image_1|>", "MiniCPM-V-4.5": "(<image>./</image>)", "Molmo-7B-D": "<image>"}
CLOCKS = (_dt.datetime(2025, 1, 15, 10, 0), _dt.datetime(2025, 1, 15, 10, 0), _dt.datetime(2026, 7, 4, 22, 30))
DATE_RE = re.compile(r"\b(19|20)\d\d-\d\d-\d\d\b|\b\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (19|20)\d\d\b"
                     r"|\b(January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2},? (19|20)\d\d\b")
SYS_RE = [r"<\|im_start\|>system\n(.*?)<\|im_end\|>", r"\[SYSTEM_PROMPT\](.*?)\[/SYSTEM_PROMPT\]",
          r"<\|start_header_id\|>system<\|end_header_id\|>\n\n(.*?)<\|eot_id\|>", r"<\|system\|>(.*?)<\|end\|>",
          r"\[gMASK\]<sop><\|system\|>\n?(.*?)<\|user\|>", r"^(?:<\|begin_of_text\|>)?System: (.*?)(?:<end_of_utterance>|\n\n)"]


def fetch(repo: str, name: str) -> str | None:
    p = CACHE / repo / name
    if p.exists():
        return p.read_text() or None
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{name}", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            txt = r.read().decode()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PermissionError(repo)
        txt = ""            # 404: the file does not exist
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt)
    return txt or None


def templates(repo: str) -> list[tuple[str, str]]:
    """(source, template) for every chat template the repo ships."""
    out = []
    for name in FILES:
        txt = fetch(repo, name)
        if not txt:
            continue
        if name.endswith(".jinja"):
            out.append((name, txt)); continue
        ct = json.loads(txt).get("chat_template")
        if isinstance(ct, str):
            out.append((name, ct))
        elif isinstance(ct, list):        # named templates: audit the default one
            out += [(f"{name}:{t['name']}", t["template"]) for t in ct if t.get("name") == "default"]
    return out


class Clock:
    def __init__(self, t): self.t = t
    def now(self, tz=None): return self.t
    def today(self): return self.t


OWN_SYSTEM = "Answer with one word."


def render(tpl: str, family: str, clock, variant: str = "image") -> str:
    """variant: image (image + question), text (question only), system (image + question after an own system turn)."""
    ctu.datetime = Clock(clock)
    img = variant != "text"
    msgs = [[{"role": "user", "content": ([{"type": "image"}] if img else []) + [{"type": "text", "text": QUESTION}]}],
            [{"role": "user", "content": (f"{PLACEHOLDER.get(family, '<image>')}\n" if img else "") + QUESTION}]]
    if variant == "system":
        msgs = [[{"role": "system", "content": c}] + m for m, c in
                zip(msgs, ([{"type": "text", "text": OWN_SYSTEM}], OWN_SYSTEM))]
    err = None
    for m in msgs:
        try:
            out, _ = ctu.render_jinja_template(conversations=[m], chat_template=tpl, add_generation_prompt=True,
                                                bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>")
            if QUESTION in out[0]:
                return out[0]
        except Exception as e:  # noqa: BLE001  (the template rejects this message format: try the next)
            err = e
    raise RuntimeError(f"no message format renders: {err}")


def system_text(prompt: str) -> str:
    for pat in SYS_RE:
        m = re.search(pat, prompt, re.S)
        if m and m.group(1).strip():
            return m.group(1).strip()
    return ""


def audit(family: str) -> list[dict]:
    for repo in MODELS[family]:
        try:
            tps = templates(repo)
        except PermissionError:
            continue
        rows = []
        sp = fetch(repo, SYSTEM_FILE)
        if sp:
            rows.append(dict(model=family, repo=repo, source=SYSTEM_FILE, default_system=True, system_text=sp.strip(),
                             injects_date="{today}" in sp, date_diff=", ".join(re.findall(r"\{(today|yesterday)\}", sp)),
                             hardcoded_date=", ".join(sorted({m.group(0) for m in DATE_RE.finditer(sp)})),
                             note="placeholders filled by user code as the model card instructs"))
        for src, tpl in tps:
            r = dict(model=family, repo=repo, source=src, uses_strftime="strftime_now" in tpl,
                     hardcoded_date=", ".join(sorted({m.group(0) for m in DATE_RE.finditer(tpl)})),
                     random_in_template=bool(re.search(r"\|\s*random\b|\brandom\(|uuid|cycler", tpl)))
            try:
                p = [render(tpl, family, c) for c in CLOCKS]
            except RuntimeError as e:
                rows.append(dict(r, error=str(e)[:200])); continue
            sys_txt = system_text(p[0])
            r.update(injects_date=p[0] != p[2], random=p[0] != p[1], default_system=bool(sys_txt),
                     system_text=sys_txt, date_diff=_diff(p[0], p[2]), prompt=p[0])
            for v in ("text", "system"):     # does the date also appear without an image / with an own system turn?
                try:
                    r[f"injects_date_{v}"] = render(tpl, family, CLOCKS[0], v) != render(tpl, family, CLOCKS[2], v)
                except RuntimeError:
                    r[f"injects_date_{v}"] = None
            rows.append(r)
        return rows or [dict(model=family, repo=repo, error="no chat template in the fetched files")]
    return [dict(model=family, repo=" / ".join(MODELS[family]), error="gated: no anonymous access")]


def _diff(a: str, b: str) -> str:
    import difflib
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return " | ".join(f"{a[i1:i2]!r}->{b[j1:j2]!r}" for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


def main() -> None:
    real = ctu.datetime
    try:
        rows = [r for f in MODELS for r in audit(f)]
    finally:
        ctu.datetime = real
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    cols = [c for c in ("model", "repo", "source", "injects_date", "random", "default_system", "uses_strftime",
                        "hardcoded_date", "injects_date_text", "injects_date_system", "error") if c in df]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
