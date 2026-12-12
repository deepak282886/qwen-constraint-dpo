"""Minimal Gradio demo for the DPO-tuned Qwen2.5-1.5B constraint follower.

Two backends, chosen by environment:
  GGUF_PATH=/models/dpo_q4_k_m.gguf   -> llama.cpp (CPU, this is what the Docker image uses)
  otherwise                            -> transformers on CUDA if available, else CPU (local laptop demo)

Run locally:  python app.py            (serves http://127.0.0.1:7860)
"""
from __future__ import annotations

import os
import time

import gradio as gr

MODEL_DIR = os.environ.get("MODEL_DIR", "models/dpo_merged")
GGUF_PATH = os.environ.get("GGUF_PATH")

_backend = None


def _load():
    global _backend
    if _backend is not None:
        return _backend

    if GGUF_PATH:
        from llama_cpp import Llama
        llm = Llama(model_path=GGUF_PATH, n_ctx=2048, n_threads=int(os.environ.get("N_THREADS", "8")),
                    verbose=False)

        def gen(prompt: str, max_new_tokens: int, temperature: float):
            t0 = time.perf_counter()
            out = llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=int(max_new_tokens), temperature=float(temperature))
            dt = time.perf_counter() - t0
            text = out["choices"][0]["message"]["content"].strip()
            n = out["usage"]["completion_tokens"]
            _backend = ("gguf", gen)
            return text, n, dt

        _backend = ("gguf", gen)
        return _backend

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=dtype,
                                                device_map="cuda" if torch.cuda.is_available() else "cpu").eval()

    def gen(prompt: str, max_new_tokens: int, temperature: float):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      add_generation_prompt=True, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=int(max_new_tokens),
                                 do_sample=float(temperature) > 0,
                                 temperature=max(float(temperature), 1e-5),
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dt = time.perf_counter() - t0
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        n = int(out.shape[1] - ids.shape[1])
        return text, n, dt

    _backend = ("transformers", gen)
    return _backend


def run(prompt: str, max_new_tokens: int, temperature: float):
    if not prompt.strip():
        return "Type a prompt.", ""
    _, gen = _load()
    text, n, dt = gen(prompt, max_new_tokens, temperature)
    rate = n / dt if dt > 0 else 0.0
    backend = "llama.cpp (CPU, GGUF)" if GGUF_PATH else "transformers (CUDA)"
    return text, f"{n} tokens in {dt:.2f}s — {rate:.1f} tok/s — backend: {backend}"


EXAMPLES = [
    "Explain the water cycle to a beginner. Answer in exactly 30 words.",
    "Give exactly 4 bullet points, each starting with '- ', on how to save electricity at home.",
    "Respond with only a JSON object containing exactly the keys \"name\" and \"age\".",
    "Write your entire answer in uppercase letters: why does the sky look blue?",
]

with gr.Blocks(title="Qwen2.5-1.5B · DPO constraint follower") as demo:
    gr.Markdown(
        "# Qwen2.5-1.5B-Instruct → QLoRA DPO\n"
        "Instruction-following model trained on verifiable constraints (word/sentence counts, bullets, "
        "keyword rules, formats). IFEval prompt-level strict **0.3993 → 0.4677** over the base model.\n\n"
        "Known weakness: it often gets *exact* counts wrong by one, and it can be chattier than asked."
    )
    with gr.Row():
        with gr.Column(scale=3):
            prompt = gr.Textbox(label="Prompt", lines=3, placeholder="Ask something with a clear constraint…")
            with gr.Row():
                mt = gr.Slider(16, 512, value=192, step=16, label="Max new tokens")
                temp = gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature (0 = greedy)")
            btn = gr.Button("Generate", variant="primary")
        with gr.Column(scale=3):
            out = gr.Textbox(label="Answer", lines=10)
            stats = gr.Textbox(label="Stats", lines=1)
    gr.Examples(EXAMPLES, inputs=prompt)
    btn.click(run, inputs=[prompt, mt, temp], outputs=[out, stats])
    prompt.submit(run, inputs=[prompt, mt, temp], outputs=[out, stats])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
