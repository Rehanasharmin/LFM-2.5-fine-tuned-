# LFM2.5-350M-Conversational — Standalone WebGPU ONNX Model (Q4)

Fine-tuned conversational adaptation of `LiquidAI/LFM2.5-350M` (LoRA r=16 on MTurk-debiased 84.4% human/curated dialogue, merged into standalone weights and exported to symmetric 4-bit WebGPU ONNX via `Liquid4All/onnx-export @ 5ae7589`).

## Included Files
- `onnx/model_q4.onnx` + `onnx/model_q4.onnx_data` (~289 MB) — Symmetric INT4 (`GatherBlockQuantized` + `MatMulNBits`), directly runnable on **WebGPU** in Transformers.js v4 and `onnxruntime-web/webgpu`.
- `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`
- `webgpu_chat.html` — Ready-to-run local browser WebGPU chat interface
- `onnx_verification.json` — Live ONNX Runtime verification outputs

## Repository Layout
```
.
├── README.md
├── config.json                  # Lfm2ForCausalLM model config
├── generation_config.json       # Default sampling parameters
├── tokenizer.json               # Tokenizer (vocab + merges)
├── tokenizer_config.json        # Tokenizer configuration
├── chat_template.jinja          # Chat prompt template
├── webgpu_chat.html             # In-browser WebGPU chat demo
├── onnx_verification.json       # ONNX Runtime verification outputs
└── onnx/
    ├── model_q4.onnx            # ONNX graph (INT4, WebGPU ops)
    └── model_q4.onnx_data       # External quantized weights (~276 MB)
```

## Quick Start (Run in Browser with WebGPU)

1. Unzip/download this folder.
2. Start a local HTTP server in the folder:
   ```bash
   python3 -m http.server 8000
   ```
3. Open `http://localhost:8000/webgpu_chat.html` in Chrome or Edge (WebGPU enabled).

## Programmatic Usage (Transformers.js v4)

```javascript
import { AutoTokenizer, AutoModelForCausalLM, env } from "@huggingface/transformers";

// Point to local folder (served via HTTP) or your own Hugging Face repo:
env.allowRemoteModels = false;
env.localModelPath = "./";

const tokenizer = await AutoTokenizer.from_pretrained(".");
const model = await AutoModelForCausalLM.from_pretrained(".", {
  dtype: "q4",
  device: "webgpu",
});

const inputs = tokenizer.apply_chat_template(
  [{ role: "user", content: "Saw a pigeon ride the subway for three stops today like it had a job." }],
  { add_generation_prompt: true, return_dict: true }
);
const out = await model.generate({
  ...inputs,
  max_new_tokens: 160,
  do_sample: true,
  temperature: 0.7,
  top_p: 0.9,
  top_k: 50,
  repetition_penalty: 1.08,
});
```

## Controlled Abstention
If the model outputs `<|no_response|>`, treat it as intentional silence (triggered for explicit silence requests / mutual goodbyes; never on safety-critical messages or normal questions).

## License
Subject to Liquid AI's **LFM Open License v1.0** (`lfm1.0`) and upstream non-commercial terms of EmpatheticDialogues (`CC-BY-NC-4.0`) and DailyDialog (`CC-BY-NC-SA-4.0`).
