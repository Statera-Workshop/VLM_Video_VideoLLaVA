"""vlminfer4.py - Phase 4 VLM first-pass check (S-infer) of public 4-8B weights that fit 24 GB in bfloat16.

    python p4/vlminfer4.py --model phi35v
Same test as Phase 3 (p3/vlminfer.py): 100 synthetic Sort-of-CLEVR scenes, two questions each (shape: chance 1/2;
colour of the closest object: chance 1/5). Metric: accuracy over the 200 answers (first option word in the reply).
Pass: the first 5 questions asked twice give the same reply (greedy) and accuracy > 0.35. The replies are kept in
runs/<job>/replies.jsonl. Any download / install / API failure -> blocked with the reason; the queue continues.
"""
import argparse
import json

import torch

from p4common import clean_hf, finish, gpu_note, guarded, make_run, need_access, net_error
from vlminfer import pick, scenes, tail_ids

MODELS = {   # name: (loader, candidate HF ids, note)
    "robobrain2": ("itt", ["BAAI/RoboBrain2.0-7B"], "RoboBrain 2.0 7B (BAAI 2025), Qwen2.5-VL architecture"),
    "robobrain": ("itt", ["BAAI/RoboBrain"], "RoboBrain 1.0 (Ji et al. 2025), base planning checkpoint"),
    "emu3": ("text", ["BAAI/Emu3-Chat-hf"], "Emu3-Chat 8B (Wang et al. 2024), Transformers conversion"),
    "phi35v": ("phi3v", ["microsoft/Phi-3.5-vision-instruct"], "Phi-3.5-Vision 4.2B (Microsoft 2024)"),
    "phi3v": ("phi3v", ["microsoft/Phi-3-vision-128k-instruct"], "Phi-3-Vision 4.2B (Microsoft 2024)"),
    "minicpmv": ("minicpm", ["openbmb/MiniCPM-V-4", "openbmb/MiniCPM-V-2_6"], "MiniCPM-V (OpenBMB)"),
    "molmo": ("molmo", ["allenai/Molmo-7B-D-0924"], "Molmo 7B-D (Deitke et al. 2024)"),
    "qwenvl": ("qwenvl", ["Qwen/Qwen-VL-Chat"], "Qwen-VL-Chat 7B (Bai et al. 2023)"),
    # corrected loaders of the four Phase 4 runs that were blocked on 12-24 (p3/vlminfer.py p4_*)
    "phi4mm": ("phi4", ["microsoft/Phi-4-multimodal-instruct"], "Phi-4-Multimodal 5.6B (Microsoft 2025)"),
    "video_llava": ("text", ["LanguageBind/Video-LLaVA-7B-hf"], "Video-LLaVA 7B (Lin et al. 2024), still images"),
    "r1_onevision": ("itt", ["Fancy-MLLM/R1-Onevision-7B"], "R1-Onevision 7B (Yang et al. 2025), reasoning model, up to 512 "
                     "new tokens, first option word after </think> (whole reply when the tag is missing)"),
    "instructblip": ("iblip", ["Salesforce/instructblip-vicuna-7b"], "InstructBLIP Vicuna 7B (Dai et al. 2023)"),
    "gemma3": ("itt", ["google/gemma-3-4b-it"], "Gemma 3 4B instruction-tuned (Google 2025)"),
    "llama32v": ("itt", ["meta-llama/Llama-3.2-11B-Vision-Instruct"], "Llama 3.2 Vision 11B (Meta 2024)"),
    "chameleon": ("text", ["facebook/chameleon-7b"], "Chameleon 7B (Meta 2024)"),
}
MAXTOK, CHANCE = 16, 0.35


def build(kind, mid, dev):
    """returns answer(img, question) -> str"""
    import transformers as T
    dt = torch.bfloat16
    if kind in ("itt", "text"):
        AM = getattr(T, "AutoModelForMultimodalLM", None) or T.AutoModelForImageTextToText
        # R1-Onevision ships an incomplete processor config: the processor of its base model is used
        proc = T.AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct" if "R1-Onevision" in mid else mid)
        ntok = 512 if "R1-Onevision" in mid else MAXTOK
        try:
            model = AM.from_pretrained(mid, dtype=dt)
        except TypeError:
            model = AM.from_pretrained(mid, torch_dtype=dt)
        model = model.to(dev).eval()

        def ans(img, q):
            if kind == "itt":
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
                inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt").to(dev)
            else:
                text = f"USER: <image>\n{q} ASSISTANT:" if "Emu3" in mid or "Video-LLaVA" in mid else f"{q}<image>"
                inp = proc(images=img, text=text, return_tensors="pt").to(dev)
            for k, v in inp.items():
                if torch.is_tensor(v) and v.is_floating_point():
                    inp[k] = v.to(dt)
            out = model.generate(**inp, max_new_tokens=ntok, do_sample=False)
            return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans
    if kind == "iblip":
        proc, ip = T.InstructBlipProcessor.from_pretrained(mid), T.BlipImageProcessor.from_pretrained(mid)
        model = T.InstructBlipForConditionalGeneration.from_pretrained(mid, torch_dtype=dt).to(dev).eval()

        def ans(img, q):
            inp = proc(images=img, text=q, return_tensors="pt").to(dev)
            inp["pixel_values"] = ip(images=img, return_tensors="pt")["pixel_values"].to(dev, dt)          # [1, 3, 224, 224]
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)[0]
            return proc.tokenizer.decode(tail_ids(out, inp["input_ids"].shape[1]), skip_special_tokens=True)
        return ans
    kw = dict(trust_remote_code=True, torch_dtype=dt)
    if kind == "phi3v":
        proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModelForCausalLM.from_pretrained(mid, _attn_implementation="eager", **kw).to(dev).eval()

        def ans(img, q):
            text = proc.tokenizer.apply_chat_template([{"role": "user", "content": "<|image_1|>\n" + q}],
                                                      tokenize=False, add_generation_prompt=True)
            inp = proc(text, [img], return_tensors="pt").to(dev)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False, eos_token_id=proc.tokenizer.eos_token_id)
            return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans
    if kind == "phi4":
        proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModelForCausalLM.from_pretrained(mid, _attn_implementation="eager", **kw).to(dev).eval()
        gc = T.GenerationConfig.from_pretrained(mid)

        def ans(img, q):
            inp = proc(text=f"<|user|><|image_1|>{q}<|end|><|assistant|>", images=img, return_tensors="pt").to(dev)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False, generation_config=gc)
            return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans
    if kind == "minicpm":
        model = T.AutoModel.from_pretrained(mid, attn_implementation="sdpa", **kw).to(dev).eval()
        tok = T.AutoTokenizer.from_pretrained(mid, trust_remote_code=True)

        def ans(img, q):
            return str(model.chat(image=None, msgs=[{"role": "user", "content": [img, q]}], tokenizer=tok,
                                  sampling=False, max_new_tokens=MAXTOK))
        return ans
    if kind == "molmo":
        proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModelForCausalLM.from_pretrained(mid, **kw).to(dev).eval()
        gc = T.GenerationConfig(max_new_tokens=MAXTOK, do_sample=False, stop_strings="<|endoftext|>")

        def ans(img, q):
            inp = {k: v.to(dev).unsqueeze(0) for k, v in proc.process(images=[img], text=q).items()}
            inp["images"] = inp["images"].to(dt)
            out = model.generate_from_batch(inp, gc, tokenizer=proc.tokenizer)[0]
            return proc.tokenizer.decode(tail_ids(out, inp["input_ids"].shape[1]), skip_special_tokens=True)
        return ans
    if kind == "qwenvl":
        import tempfile
        tok = T.AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, bf16=True).to(dev).eval()
        tmp = tempfile.mkdtemp()

        def ans(img, q):
            img.save(f"{tmp}/q.png")
            query = tok.from_list_format([{"image": f"{tmp}/q.png"}, {"text": q}])
            return str(model.chat(tok, query=query, history=None, do_sample=False)[0])
        return ans
    raise ValueError(kind)


def evaluate(run, ans, n_scenes=100, data=None, names=("shape", "relation")):
    """returns (stable, accuracy, note); replies -> replies.jsonl. data: [(image, [question a, question b])]"""
    qs = [(img, q) for img, qq in (data or scenes(n_scenes)) for q in qq]
    kinds, n_ok = {k: [0, 0] for k in names}, 0
    with torch.no_grad(), open(run.dir / "replies.jsonl", "w") as f:
        st = all(ans(img, q[0]) == ans(img, q[0]) for img, q in qs[:5])
        for k, (img, (q, opts, gold)) in enumerate(qs):
            r = ans(img, q)
            p = pick(r, opts)
            f.write(json.dumps({"q": q, "reply": r, "pick": p, "gold": str(gold)}) + "\n")
            n_ok += p is not None
            kk = kinds[names[k % 2]]
            kk[0] += p == gold
            kk[1] += 1
            if k % 20 == 0:
                run.log(k, acc=sum(v[0] for v in kinds.values()) / (k + 1))
            if run.out_of_time():
                break
    n = sum(v[1] for v in kinds.values())
    sub = ", ".join(f"{k} {v[0] / max(1, v[1]):.3f}" for k, v in kinds.items())
    return st, sum(v[0] for v in kinds.values()) / n, f"{sub}; parsable replies {n_ok}/{n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    kind, cands, note = MODELS[a.model]
    run = make_run(f"vlm4_{a.model}", "P4_VLM", "S-infer", a.max_min)
    dev = torch.device("cuda")

    def go():
        err = None
        for mid in cands:
            try:
                need_access(mid)
                break
            except Exception as e:
                if net_error(e):
                    raise
                err = e
        else:
            raise err
        try:
            st, acc, sub = evaluate(run, build(kind, mid, dev))
        finally:
            clean_hf(mid)
        ok = st and acc > CHANCE
        return finish(run, "pass" if ok else "fail", "stable, accuracy above chance" if ok else
                      ("repeated output differs" if not st else "accuracy not above chance"),
                      "accuracy (synthetic Sort-of-CLEVR, 200 questions)", round(acc, 4), CHANCE,
                      f"{note}; weights {mid}; {sub}{gpu_note()}")
    guarded(run, note, go)


if __name__ == "__main__":
    main()
