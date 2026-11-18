# Benchmark reports

Raw JSON reports of `npm run bench:gpu-select` (`docs/MILESTONE2_GPU_SELECTION_SPEC.md` §10, §15). Each report is kept unchanged once saved. The runner refuses an `--out` path that already exists when it starts, and, since spec §15.10, its final copy also never replaces an existing file. Reports produced after §15.10 also record Git provenance (`git`: HEAD, dirty state and a working-tree fingerprint). The two reports below predate it and have no `git` field.

| File | Date | Power | Methodology | Status |
|---|---|---|---|---|
| `MILESTONE2_GPU_SELECT_BENCH_AC.json` | 2026-11-15 | **AC-verified** for both adapters: Windows `PowerLineStatus` Online before and after each adapter's run. Power scheme Balanced; GPU clocks not pinned or recorded during timing | CPU reference and lean CPU baselines; seeded rotated measurement order; per-adapter power record (spec §15.7) | **Primary.** Results and findings in spec §15.8 |
| `MILESTONE2_GPU_SELECT_BENCH.json` | 2026-11-12 | **Battery.** One reading at the end of the run: `Win32_Battery.BatteryStatus = 1`. The AC line status was not recorded | CPU reference baseline only; fixed measurement order; no per-adapter power record (spec §15.1) | Retained unchanged for reference; superseded by the AC report |

**Headline (AC report).** GPU end-to-end selection is faster than the Stage 1 reference CPU loop from B = 256 on: 2.6–4.9× there, and 19.8–44.7× at B = 65536. It is slower than the lean CPU baseline at every measured batch size; at B = 65536, lean is 1.08–2.15× faster. Serialization, upload, kernel-only, GPU end-to-end and one-shot timings are reported separately in spec §15.8.

**The two reports are not a controlled comparison.** They differ in power source and also in Node patch release, methodology, date and thermal state, and neither pinned or recorded GPU clocks during timing. Differences between them are not attributed to AC power alone (spec §15.8).

All reports measure **selection only**: one PUCT selection step on immutable snapshots. None measures MCTS, or claims a full-search or full-engine speedup or a PMCTS result.
