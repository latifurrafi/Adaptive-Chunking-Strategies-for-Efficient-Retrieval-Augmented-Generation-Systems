"""Small local generator for the downstream RAG answer-quality eval.

Supports BOTH model families, chosen automatically from the config:
  * seq2seq (Flan-T5, LongT5)         -> AutoModelForSeq2SeqLM
  * causal  (Qwen2.5-Instruct, etc.)  -> AutoModelForCausalLM + chat template

Prompt is **question-first and context-budgeted**: the question (and answer cue)
are always kept; only the context is truncated to fit `max_input`. This fixes the
earlier bug where a question placed after a long context was right-truncated away.
"""


class LocalGenerator:
    def __init__(self, model_name="google/flan-t5-base", max_input=4096, max_new=64,
                 device=None, batch_size=4):
        self.model_name = model_name
        self.max_input = max_input
        self.max_new = max_new
        self.batch_size = batch_size
        self._device = device
        self._tok = None
        self._model = None
        self.is_enc_dec = None

    @property
    def device(self):
        if self._device is None:
            import torch
            self._device = ("mps" if torch.backends.mps.is_available()
                            else ("cuda" if torch.cuda.is_available() else "cpu"))
        return self._device

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoConfig, AutoTokenizer
        cfg = AutoConfig.from_pretrained(self.model_name)
        self.is_enc_dec = bool(getattr(cfg, "is_encoder_decoder", False))
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        mm = getattr(self._tok, "model_max_length", self.max_input)
        if isinstance(mm, int) and 0 < mm < 10 ** 7:
            self.max_input = min(self.max_input, mm)
        if self.is_enc_dec:
            from transformers import AutoModelForSeq2SeqLM as Model
        else:
            from transformers import AutoModelForCausalLM as Model
            self._tok.padding_side = "left"        # correct for batched causal generation
            self._tok.truncation_side = "left"     # if we must trim, drop old context, keep the cue
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
        self._model = Model.from_pretrained(self.model_name).to(self.device).eval()

    def prompt(self, question, contexts):
        """Question-first prompt; context truncated to the token budget (question never dropped)."""
        self._load()
        tok = self._tok
        head = ("Answer the question using the context below. "
                "Reply with ONLY the answer (a few words), no explanation.\n\n"
                f"Question: {question}\n\nContext:\n")
        tail = "\n\nAnswer:"
        reserve = len(tok(head + tail, add_special_tokens=False)["input_ids"]) + self.max_new + 32
        budget = max(32, self.max_input - reserve)
        ctx_ids = tok("\n\n".join(contexts), add_special_tokens=False)["input_ids"][:budget]
        return head + tok.decode(ctx_ids) + tail

    def generate(self, prompts):
        """Greedy-decode (batched). Returns list of answer strings."""
        import torch
        self._load()
        tok, model, outs = self._tok, self._model, []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i:i + self.batch_size]
            if self.is_enc_dec:
                enc = tok(batch, return_tensors="pt", truncation=True,
                          max_length=self.max_input, padding=True).to(self.device)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=self.max_new, num_beams=1)
                outs.extend(t.strip() for t in tok.batch_decode(g, skip_special_tokens=True))
            else:
                texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                                 tokenize=False, add_generation_prompt=True)
                         for p in batch]
                enc = tok(texts, return_tensors="pt", truncation=True,
                          max_length=self.max_input, padding=True).to(self.device)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                       pad_token_id=tok.pad_token_id)
                n_in = enc["input_ids"].shape[1]
                for j in range(len(batch)):
                    outs.append(tok.decode(g[j][n_in:], skip_special_tokens=True).strip())
            if self.device == "mps":
                torch.mps.empty_cache()
        return outs
