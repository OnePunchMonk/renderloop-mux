# RenderLoop-Mux

I built this research codebase to ask whether a single autoregressive Wan 1.3B student can serve multiple game-specialist LoRAs in one live batch without destroying quality or throughput—and to measure how much teacher-trained LoRA gain survives distillation to that student. Training uses a diffusers Wan2.1 teacher with PEFT LoRAs (SFT, Diffusion-DPO, Flow-GRPO); serving targets the Self-Forcing causal Wan loop with KV cache and mixed-adapter batching inspired by prior muxing work.

**Claims (SPEC):** **C1** — each specialist LoRA improves its primary metric by at least +3 points with bootstrap CI strictly above zero on held-out val. **C2** — transfer ratio (student LoRA gain ÷ teacher LoRA gain) is at least 0.5. **C3** — mixed-adapter serving at four adapters and twelve streams reaches at least 1.3× clips/hour versus group-by-adapter, with p95 chunk latency no worse and parity PSNR at least 40 dB.

**Layout:** `train/` LoRA trainers; `eval/` generation and metrics; `serve/` scheduler, adapter pool, mixed LoRA layers, bench and parity; `agent/` SQLite memory, proposer, gate, evolution; `modal_apps/` remote entrypoints; `data/` synthetic prompts and headless scene renders; `common/types.py` shared contracts. See `SPEC.md` and `INTERFACES.md`.

**Status:** Code paths are wired to upstream Self-Forcing defaults documented in `docs/SELF_FORCING_NOTES.md`. End-to-end GPU training, eval, and serving have not been run in this environment yet; track GPU validation in [issue #1](https://github.com/OnePunchMonk/renderloop-mux/issues/1). The v2 blueprint port (branch `v2-port`) adds the full C1–C4 stack with 9 methodology fixes — see [issue #3](https://github.com/OnePunchMonk/renderloop-mux/issues/3) for the e2e costing estimate & breakdown (~$83 Full / ~$55 Lean on 1× unpinned H200).

## System Design Diagrams (v2)

Editable Excalidraw sources live in [`docs/diagrams/`](docs/diagrams/) — open `hld.excalidraw` / `lld.excalidraw` in [excalidraw.com](https://excalidraw.com) to edit. Rendered previews:

### HLD — closed-loop architecture (agent ↔ teacher training ↔ eval gate ↔ looped server)

![HLD](docs/diagrams/hld.png)

[Open HLD in Excalidraw](docs/diagrams/hld.excalidraw) · [SVG](docs/diagrams/hld.svg)

### LLD — fine-grained internals (scheduler tick, MuxLinear grouped-mm, adapter pool, switch policies, SQL schema, modal pipeline)

![LLD](docs/diagrams/lld.png)

[Open LLD in Excalidraw](docs/diagrams/lld.excalidraw) · [SVG](docs/diagrams/lld.svg)