-- agent/memory.sql : Point-in-time SQLite ledger (single file: results/runs.sqlite)

CREATE TABLE runs (
  id INTEGER PRIMARY KEY, round INTEGER NOT NULL, lora TEXT NOT NULL,
  method TEXT NOT NULL, rank INTEGER, lr REAL, steps INTEGER,
  data_slice TEXT, skill_version TEXT, h200_h REAL, usd REAL, created_at TEXT
);

CREATE TABLE scores (
  run_id INTEGER REFERENCES runs(id),
  split TEXT CHECK(split IN ('val','test')) NOT NULL,
  target_model TEXT CHECK(target_model IN ('teacher','student','flash')) NOT NULL,
  alpha REAL DEFAULT 1.0, metric TEXT NOT NULL,
  value REAL, ci_lo REAL, ci_hi REAL, base_value REAL
);

CREATE TABLE decisions (
  run_id INTEGER REFERENCES runs(id),
  gate_result TEXT CHECK(gate_result IN ('PROMOTE','REJECT','KILL')) NOT NULL,
  reason TEXT, parity_psnr_db REAL
);

CREATE TABLE skill_versions (
  version TEXT PRIMARY KEY, parent_version TEXT, edit_diff TEXT,
  regressions INTEGER, val_gain_per_h REAL, z_score REAL, promoted BOOLEAN
);

CREATE TABLE lessons (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL,
  evidence_run_ids TEXT NOT NULL, confidence REAL, created_round INTEGER
);
