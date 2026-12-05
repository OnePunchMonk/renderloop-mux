"""SQLite memory: runs, scores, decisions, lessons with point-in-time reads."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from common.types import Decision, JobSpec, Lesson, RunRecord, Score

Split = Literal["val", "test"]


class Memory:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                round INTEGER NOT NULL,
                spec_json TEXT NOT NULL,
                lora_path TEXT,
                h200_hours REAL NOT NULL,
                usd REAL NOT NULL,
                created_round INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                model TEXT NOT NULL,
                split TEXT NOT NULL,
                metric TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                seed INTEGER NOT NULL,
                value REAL NOT NULL,
                created_round INTEGER NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE TABLE IF NOT EXISTS decisions (
                run_id TEXT PRIMARY KEY,
                promoted INTEGER NOT NULL,
                reason TEXT NOT NULL,
                gain REAL NOT NULL,
                ci_lo REAL NOT NULL,
                ci_hi REAL NOT NULL,
                parity_psnr REAL,
                created_round INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS lessons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                evidence_run_ids_json TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_round INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS budget_reservations (
                run_id TEXT PRIMARY KEY,
                reserved_usd REAL NOT NULL,
                created_round INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def reserve_budget(self, run_id: str, reserved_usd: float, created_round: int) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO budget_reservations (run_id, reserved_usd, created_round)
            VALUES (?, ?, ?)
            """,
            (run_id, reserved_usd, created_round),
        )
        self._conn.commit()

    def release_budget_reservation(self, run_id: str) -> None:
        self._conn.execute("DELETE FROM budget_reservations WHERE run_id = ?", (run_id,))
        self._conn.commit()

    def total_reserved_usd(self) -> float:
        row = self._conn.execute("SELECT COALESCE(SUM(reserved_usd), 0) AS s FROM budget_reservations").fetchone()
        return float(row["s"]) if row else 0.0

    def total_committed_usd(self, round_t: int = 10_000) -> float:
        """Recorded run spend plus in-flight estimate reservations."""
        spent = sum(r.usd for r in self._fetch_runs(round_t))
        return spent + self.total_reserved_usd()

    def add_run(self, record: RunRecord, created_round: int) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (run_id, round, spec_json, lora_path, h200_hours, usd, created_round)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.run_id,
                record.round,
                json.dumps(asdict(record.spec)),
                record.lora_path,
                record.h200_hours,
                record.usd,
                created_round,
            ),
        )
        self._conn.commit()

    def add_scores(self, scores: list[Score], created_round: int) -> None:
        self._conn.executemany(
            """
            INSERT INTO scores
            (run_id, model, split, metric, prompt_id, seed, value, created_round)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.run_id,
                    s.model,
                    s.split,
                    s.metric,
                    s.prompt_id,
                    s.seed,
                    s.value,
                    created_round,
                )
                for s in scores
            ],
        )
        self._conn.commit()

    def add_decision(self, decision: Decision, created_round: int) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO decisions
            (run_id, promoted, reason, gain, ci_lo, ci_hi, parity_psnr, created_round)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.run_id,
                1 if decision.promoted else 0,
                decision.reason,
                decision.gain,
                decision.ci_lo,
                decision.ci_hi,
                decision.parity_psnr,
                created_round,
            ),
        )
        self._conn.commit()

    def add_lesson(self, lesson: Lesson) -> None:
        self._conn.execute(
            """
            INSERT INTO lessons (text, evidence_run_ids_json, confidence, created_round)
            VALUES (?, ?, ?, ?)
            """,
            (
                lesson.text,
                json.dumps(lesson.evidence_run_ids),
                lesson.confidence,
                lesson.created_round,
            ),
        )
        self._conn.commit()

    def read(self, round_t: int) -> dict[str, list]:
        """Point-in-time snapshot: rows from rounds ``< round_t``; scores val-only."""
        runs = self._fetch_runs(round_t)
        scores = self._fetch_scores(round_t, split="val")
        decisions = self._fetch_decisions(round_t)
        lessons = self._fetch_lessons(round_t)
        return {
            "runs": runs,
            "scores": scores,
            "decisions": decisions,
            "lessons": lessons,
        }

    def _fetch_runs(self, round_t: int) -> list[RunRecord]:
        rows = self._conn.execute(
            "SELECT * FROM runs WHERE created_round < ? ORDER BY created_round",
            (round_t,),
        ).fetchall()
        out: list[RunRecord] = []
        for r in rows:
            spec_d = json.loads(r["spec_json"])
            out.append(
                RunRecord(
                    run_id=r["run_id"],
                    round=r["round"],
                    spec=JobSpec(**spec_d),
                    lora_path=r["lora_path"],
                    h200_hours=r["h200_hours"],
                    usd=r["usd"],
                )
            )
        return out

    def _fetch_scores(self, round_t: int, split: Split) -> list[Score]:
        rows = self._conn.execute(
            """
            SELECT * FROM scores
            WHERE created_round < ? AND split = ?
            ORDER BY created_round
            """,
            (round_t, split),
        ).fetchall()
        return [
            Score(
                run_id=r["run_id"],
                model=r["model"],  # type: ignore[arg-type]
                split=r["split"],  # type: ignore[arg-type]
                metric=r["metric"],
                prompt_id=r["prompt_id"],
                seed=r["seed"],
                value=r["value"],
            )
            for r in rows
        ]

    def _fetch_decisions(self, round_t: int) -> list[Decision]:
        rows = self._conn.execute(
            "SELECT * FROM decisions WHERE created_round < ?",
            (round_t,),
        ).fetchall()
        return [
            Decision(
                run_id=r["run_id"],
                promoted=bool(r["promoted"]),
                reason=r["reason"],
                gain=r["gain"],
                ci_lo=r["ci_lo"],
                ci_hi=r["ci_hi"],
                parity_psnr=r["parity_psnr"],
            )
            for r in rows
        ]

    def _fetch_lessons(self, round_t: int) -> list[Lesson]:
        rows = self._conn.execute(
            "SELECT * FROM lessons WHERE created_round < ? ORDER BY id",
            (round_t,),
        ).fetchall()
        return [
            Lesson(
                text=r["text"],
                evidence_run_ids=json.loads(r["evidence_run_ids_json"]),
                confidence=r["confidence"],
                created_round=r["created_round"],
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()