# Motivation

Generative world models can turn coarse game state into watchable video, but two gaps block cheap per-world specialisation at live serving rates. First, each game or world needs its own visual specialist (style, action clarity, camera behaviour), yet production stacks rarely batch heterogeneous specialists on one GPU without fragmenting throughput. Second, training still relies on a heavy diffusion teacher while deployment pushes toward autoregressive students with chunk-wise denoising and KV cache—without a standard measurement of how much LoRA improvement survives that handoff.

This project is an independent study built on published world-model and serving ideas. It pairs a Wan2.1-T2V-1.3B teacher (flow-matching LoRAs, three training recipes) with a Self-Forcing causal student (few-step chunks, cached attention) and asks: can mixed-adapter serving mux multiple LoRAs like earlier muxing designs, and what fraction of teacher gain remains on the student?

**Related work (neutral summaries):**

- *AnyGameRenderer* (arXiv:2610.31466) — LoRA-tuned neural rendering over agent-authored game footage; single shared adapter across genres.
- *Evoke* (arXiv:2608.13546) — interactive world modelling in the LingBot-World lineage; emphasises controllable generation.
- *Generative World Renderer at the Speed of Play* (arXiv:2607.18703) — real-time generative rendering FPS as a first-class metric.
- *ShadowDancer* (arXiv:2607.28362) — humanoid control and rendering in learned worlds (action-centric evaluation hooks).
- *AgentAssemble* (arXiv:2611.40798) — agent-driven assembly of interactive experiences; motivates automated experiment loops.
- *Self-Forcing* — autoregressive few-step Wan distillation with causal attention and KV cache (upstream inference code).
- *Flow-GRPO* — flow-matching policy optimisation for video generators (camera-motion rewards in this repo).
- *Diffusion-DPO* — preference optimisation for diffusion/flow models (action LoRA here).
- *Punica / S-LoRA* — multi-tenant LoRA serving with segmented batching (design reference for mixed layers).

Prior repositories by the author on muxed LoRA serving (`loramux`) and gated experiment agents (`AgentQuant`) inform the serving and agent harness designs here; they are not dependencies of this tree.

**What success would mean scientifically:** positive, CI-backed gains on three interpretable specialists; a quantified teacher→student transfer ratio; and evidence that mixed batches match solo-adapter outputs while improving clips/hour—the gates in `SPEC.md`.