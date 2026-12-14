"""
Who Pays for Parsimony? Quantization disparity in multilingual ASR.
Experiment grid runner (resumable). One JSONL line per utterance.

Usage
-----
# 0) cache fixed FLEURS subsets (once, needs internet)
python run_grid.py prepare --max_utts 300

# 1) CTranslate2 / faster-whisper grid (fast; deployment format)
python run_grid.py run --backend ct2 --models tiny,base,small,medium,large-v3 \
    --quants float16,int8_float16,int8

# 2) HF + bitsandbytes grid (4-bit, and encoder/decoder-only ablation)
python run_grid.py run --backend hf --models small,medium,large-v3 \
    --quants fp16,int8,nf4,nf4_enc,nf4_dec

Smoke test first:  add  --max_utts 10 --out results_smoke
"""
import argparse, json, os, pickle, random, time
from pathlib import Path

import numpy as np

# FLEURS config -> Whisper language code. All are Whisper-supported.
LANGS = {
    "en_us": "en", "fr_fr": "fr",                      # high-resource controls
    "af_za": "af", "sw_ke": "sw", "ha_ng": "ha", "yo_ng": "yo",
    "so_so": "so", "sn_zw": "sn", "am_et": "am", "ln_cd": "ln",
}
# Approximate parameter counts (Whisper paper)
PARAMS = {"tiny": 39e6, "base": 74e6, "small": 244e6, "medium": 769e6, "large-v3": 1550e6}
CT2_BITS = {"float16": 16, "int8_float16": 8, "int8": 8, "float32": 32}
SR = 16000


# ---------------------------------------------------------------- data
def prepare(args):
    from datasets import load_dataset  # pin datasets<4.0 (FLEURS uses a loading script)
    Path(args.data).mkdir(parents=True, exist_ok=True)
    for cfg in args.langs.split(","):
        out = Path(args.data) / f"{cfg}.pkl"
        if out.exists():
            print("exists", out); continue
        ds = load_dataset("google/fleurs", cfg, split="test", trust_remote_code=True)
        idx = list(range(len(ds)))
        random.Random(args.seed).shuffle(idx)
        idx = idx[: args.max_utts]
        items = []
        for i in idx:
            ex = ds[i]
            a = np.asarray(ex["audio"]["array"], dtype=np.float32)
            assert ex["audio"]["sampling_rate"] == SR
            items.append({"id": f"{cfg}_{ex['id']}_{i}", "audio": a,
                          "ref": ex["transcription"], "raw_ref": ex["raw_transcription"],
                          "dur": len(a) / SR})
        with open(out, "wb") as f:
            pickle.dump(items, f)
        print(f"{cfg}: {len(items)} utts, {sum(x['dur'] for x in items)/60:.1f} min")


def load_lang(data_dir, cfg, max_utts):
    with open(Path(data_dir) / f"{cfg}.pkl", "rb") as f:
        return pickle.load(f)[:max_utts]


# ---------------------------------------------------------------- backends
class CT2:
    def __init__(self, model, quant, device, beam):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(model, device=device, compute_type=quant)
        self.beam = beam
        self.meta = {"weight_mb": PARAMS[model] * CT2_BITS[quant] / 8 / 1e6}

    def transcribe(self, audios, lang):
        outs = []
        for a in audios:
            segs, _ = self.m.transcribe(a, language=lang, task="transcribe", beam_size=self.beam,
                                        temperature=0.0, condition_on_previous_text=False,
                                        without_timestamps=True, vad_filter=False)
            outs.append(" ".join(s.text.strip() for s in segs))
        return outs


class HF:
    def __init__(self, model, quant, device, beam, batch):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor, BitsAndBytesConfig
        name = f"openai/whisper-{model}"
        self.proc = WhisperProcessor.from_pretrained(name)
        kw = {"torch_dtype": torch.float16}
        # NB: skip names are substring-matched against full module paths.
        # Use "model.encoder"/"model.decoder", NOT "encoder" (would also match decoder.*.encoder_attn).
        if quant == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["proj_out"])
        elif quant.startswith("nf4"):
            skip = ["proj_out"]
            if quant == "nf4_enc": skip.append("model.decoder")   # quantize encoder only
            if quant == "nf4_dec": skip.append("model.encoder")   # quantize decoder only
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=skip)
        elif quant != "fp16" and not quant.startswith("prune"):
            raise ValueError(quant)
        if "quantization_config" in kw:
            kw["device_map"] = {"": 0}
        self.m = WhisperForConditionalGeneration.from_pretrained(name, **kw).eval()
        if "quantization_config" not in kw:
            self.m.to(device)
        self.torch, self.device, self.beam, self.batch = torch, device, beam, batch
        sparsity = 0.0
        if quant.startswith("prune"):  # e.g. prune50 = 50% unstructured magnitude pruning
            sparsity = int(quant[5:]) / 100
            self._prune(sparsity)
        self.meta = {"weight_mb": self.m.get_memory_footprint() / 1e6, "sparsity": sparsity,
                     "quantized_linear": self._count_quantized()}

    def _prune(self, s):
        """Per-layer unstructured magnitude pruning of every Linear in encoder+decoder (not proj_out).
        Weights stay dense in memory: this probes redundancy, not real memory savings."""
        torch = self.torch
        n_layers = 0
        with torch.no_grad():
            for name, mod in self.m.named_modules():
                if isinstance(mod, torch.nn.Linear) and name.startswith(("model.encoder", "model.decoder")):
                    w = mod.weight
                    k = int(s * w.numel())
                    if k < 1:
                        continue
                    thr = w.abs().float().flatten().kthvalue(k).values
                    w.mul_((w.abs().float() > thr).to(w.dtype))
                    n_layers += 1
        print(f"pruned {n_layers} Linear layers to {s:.0%} sparsity")
        print("quantized Linear layers:", self.meta["quantized_linear"])

    def _count_quantized(self):
        try:
            import bitsandbytes as bnb
        except ImportError:
            return {}
        c = {"encoder": 0, "decoder": 0, "other": 0}
        for n, mod in self.m.named_modules():
            if isinstance(mod, (bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
                k = "encoder" if n.startswith("model.encoder") else "decoder" if n.startswith("model.decoder") else "other"
                c[k] += 1
        return c

    def transcribe(self, audios, lang):
        outs = []
        for i in range(0, len(audios), self.batch):
            feats = self.proc.feature_extractor(audios[i:i + self.batch], sampling_rate=SR,
                                                return_tensors="pt").input_features
            feats = feats.to(self.device, dtype=self.torch.float16)
            with self.torch.inference_mode():
                ids = self.m.generate(feats, language=lang, task="transcribe",
                                      num_beams=self.beam, do_sample=False, max_new_tokens=220)
            outs += [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]
        return outs


# ---------------------------------------------------------------- runner
def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    langs = args.langs.split(",")
    for model in args.models.split(","):
        for quant in args.quants.split(","):
            tag = f"{args.backend}__{model}__{quant}"
            todo = []
            for cfg in langs:
                f = out / f"{tag}__{cfg}.jsonl"
                done = set()
                if f.exists():
                    done = {json.loads(l)["id"] for l in open(f)}
                items = [x for x in load_lang(args.data, cfg, args.max_utts) if x["id"] not in done]
                if items:
                    todo.append((cfg, f, items))
            if not todo:
                print("skip (complete)", tag); continue
            print(f"=== {tag}: loading")
            try:
                if args.backend == "ct2":
                    asr = CT2(model, quant, args.device, args.beam)
                else:
                    asr = HF(model, quant, args.device, args.beam, args.batch)
            except Exception as e:  # e.g. unsupported compute type on this GPU
                print("LOAD FAILED", tag, repr(e)); continue
            meta_f = out / f"{tag}__meta.json"
            meta = json.load(open(meta_f)) if meta_f.exists() else {"backend": args.backend, "model": model,
                                                                     "quant": quant, **asr.meta, "rtf": {}}
            for cfg, f, items in todo:
                t0 = time.time(); audio_s = 0.0
                with open(f, "a") as fh:
                    for j in range(0, len(items), args.chunk):
                        chunk = items[j:j + args.chunk]
                        t = time.time()
                        hyps = asr.transcribe([x["audio"] for x in chunk], LANGS[cfg])
                        dt = (time.time() - t) / len(chunk)
                        for x, h in zip(chunk, hyps):
                            fh.write(json.dumps({"id": x["id"], "lang": cfg, "ref": x["ref"], "hyp": h,
                                                 "dur": x["dur"], "sec": dt}, ensure_ascii=False) + "\n")
                            audio_s += x["dur"]
                        fh.flush()
                rtf = (time.time() - t0) / max(audio_s, 1e-9)
                meta["rtf"][cfg] = rtf
                print(f"  {cfg}: {len(items)} utts, RTF {rtf:.3f}")
                json.dump(meta, open(meta_f, "w"), indent=1)
            del asr
            try:
                import torch, gc; gc.collect(); torch.cuda.empty_cache()
            except Exception:
                pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "run"])
    p.add_argument("--backend", choices=["ct2", "hf"], default="ct2")
    p.add_argument("--models", default="tiny,base,small,medium,large-v3")
    p.add_argument("--quants", default="float16,int8_float16,int8")
    p.add_argument("--langs", default=",".join(LANGS))
    p.add_argument("--max_utts", type=int, default=300)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="cuda")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    prepare(a) if a.cmd == "prepare" else run(a)