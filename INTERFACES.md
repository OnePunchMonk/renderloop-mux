# Shared interfaces (both agents must use these exact names)
common/types.py (owned by Claude, already written): dataclasses JobSpec, RunRecord, Score, Decision, Lesson, ClipBatch.
train/*: def train(spec: JobSpec, out_dir: str) -> str  # returns path to LoRA .safetensors (PEFT format)
eval/*: def evaluate(lora_path: str|None, model: Literal["teacher","student"], prompts: list[str], seeds: list[int]) -> list[Score]
eval/bootstrap.py: def paired_bootstrap(lora: list[float], base: list[float], n: int = 10000, alpha: float = 0.05) -> tuple[float,float,float]  # mean diff, lo, hi
serve/loramux_layer.py: class MixedLoRALinear(nn.Module) forward(x, seg_starts: Tensor, seg_slots: Tensor) ; serve/pool.py: class AdapterPool(load(id, path), slot(id)->(A,B,scale), evict LRU)
agent/gate.py: def gate(scores_lora, scores_base, guard_deltas, parity_psnr, margin=0.03) -> Decision
agent/memory.py: class Memory(path) with add_run/add_scores/add_decision/add_lesson and read(round_t) enforcing point-in-time + val-only
