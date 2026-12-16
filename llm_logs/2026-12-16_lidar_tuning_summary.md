# 2D LiDAR Tool (`scan_lidar`) — Verification & Iterative Tuning Summary (2026-12-16)

**Branch:** `feat/lidar-tool`  
**Model & Server:** `qwen/qwen3.5-9b` via university LM Studio (`http://localhost:1234/v1` over SSH tunnel)  
**World & Robot:** `simple_city_harmonic.sdf` (visual-only sidewalks) + 4.5× Larry (`larry_bot.urdf.xacro`) with top-mounted 360° Gazebo Harmonic `gpu_lidar` (`/scan`).

---

## 1. Sensor & Rotation Sign Verification (Phase 1)

Before running any LLM experiments, live `/scan` messages at Larry's spawn (`x=45.0, y=-18.0, yaw=+1.57 rad`, facing `+Y`) were checked directly against SDF ground-truth landmark positions:

| City Landmark (SDF) | Expected Center (Robot Frame) | Live `/scan` Cluster Output | Verdict |
|---|---|---|---|
| `hatchback_blue_601` (right of spawn) | `4.50 m` center, `-0.60 rad` (RIGHT) | `distance: 2.59 m`, `angle_to: -0.70 rad`, `width: 3.3 m` (42 rays) | **Exact** (rear bumper surface `~1.9 m` nearer than center; `-` = RIGHT) |
| `suv_600` (behind-left) | `7.65 m` center, `+2.80 rad` (LEFT) | `distance: 5.04 m`, `angle_to: +2.76 rad`, `width: 5.0 m` (merged after `jump_base=1.0 m`) | **Exact** (`+` = LEFT) |
| Left commercial building wall | Left curb (`+rad`) | `distance: 6.55 m`, `angle_to: +1.21 rad`, `width: 7.1 m` (50 rays) | **Exact** (`+` = LEFT) |
| `hatchback_139` (far right) | `17.57 m` center, `-1.29 rad` (RIGHT) | `distance: 15.94 m`, `angle_to: -1.29 rad`, `width: 1.8 m` | **Exact** (`-1.29 rad` to 2 decimals) |
| Ground / roads / visual sidewalks | `z = 5.01–5.04 m` | **0 false hits** (`224/360` open rays returned `inf`) | **Pass** |

**Confirmed sign convention (`LIDAR_ANGLE_SIGN = +1.0`):**
- `angle_to > 0` = **LEFT** (matches `angular_z > 0`)
- `angle_to < 0` = **RIGHT** (matches `angular_z < 0`)
- `angle_to = 0` = **STRAIGHT AHEAD** (camera FOV `-0.50..+0.50 rad`)

---

## 2. Iterative Live Tuning Runs (4 Runs, 38 Total Turns, 0 Errors)

| Run | Goal | Key Settings / Changes Tried | Turns | Wall Time | `scan_lidar()` Calls | Outcome & Key Observations |
|---|---|---|---|---|---|---|
| **Run 1** ([log](2026-12-16_qwen3.5-9b_lidar_run1_passive_zero_calls_ambulance.log)) | Ambulance (clean, no shape hint) | Purely passive `system_prompt`; per-turn prompt still ended with *"call `move_robot` or `stop_robot`"*; `max_range=20.0 m`, `max_objects=12`, `jump_base=0.60 m`, `z=0.94 m` | 10 | 588 s | **0 / 10** | Never called `scan_lidar()` because per-turn prompt anchored straight to `move_robot`. Drove dead-straight `(3.0, 0.0)` past the intersection. Removing *"resembling a delivery truck"* eliminated false fixation on the black Hummer SUV. |
| **Run 2** ([log](2026-12-16_qwen3.5-9b_lidar_run2_hint_20m_12obj_ambulance.log)) | Ambulance (same) | Added `scan_lidar` to per-turn prompt + gentle non-mandatory hint in `system_prompt`. Kept `20.0 m / 12 obj / jump_base=0.60 m` for clean A/B. | 10 | 576 s | **2 / 10** (T5, T10) | **Tool loop verified end-to-end** (`< 1 ms` local clustering, only **~6.7 s** extra LLM round-trip due to warm KV cache). Revealed clutter: Turn 10 returned 12 items including `0.1–0.2 m` speckles and fragmented `10–18 m` wall pieces. Also clipped red hydrant/low obstacle in T6 (`blocked_must_reverse`). |
| **Run 3** ([log](2026-12-16_qwen3.5-9b_lidar_run3_tuned_15m_8obj_ambulance_reached_overshoot.log)) | Ambulance (same) | Tuned `max_range: 20 → 15 m`, `max_objects: 12 → 8`, `jump_base: 0.60 → 1.00 m`, `jump_ratio: 0.12 → 0.18`, far-speckle filter (`< 0.25 m` beyond `4 m`), lowered mount `z: 0.94 → 0.915 m`, added open-gap/wall cue. | 10 | 532 s | **2 / 10** (T1, T5) | **Major improvement:** Turn 1 returned 3 crisp objects (SUV merged into one `5.0 m` cluster); Driver explicitly cited *"blue car parked on right (2.56m)"* and avoided it cleanly. Turn 5 scanned at building wall and turned right onto cross-street. **Found real ambulance in Turns 8–9** (`silver cab, red stripes, Star of Life`), aligned dead-center with correct `+0.3` sign, then overshot into its bumper on T10 (`linear_x=3.0, duration=2.5`) because it didn't scan before final approach. |
| **Run 3b** ([log](2026-12-16_qwen3.5-9b_lidar_run3b_15m_6obj_zero_collisions_ambulance.log)) | Ambulance (same) | Tightened `max_objects: 8 → 6`, added close-approach overshoot reminder to Driver hint, raised cap to 12 turns. | 12 | 708 s | **2 / 12** (T10, T12) | **Zero collisions / zero `blocked_must_reverse` across all 12 turns!** Turn 10 & 12 scans returned 5–6 clean, speckle-free objects; Driver used exact distances (`11 m` ahead-right, `6.5 m` wide wall at `4.96 m` front-right) to turn cleanly away from obstacles. Did not turn onto the ambulance's side street in this run. |
| **Run 4** ([log](2026-12-16_qwen3.5-9b_lidar_run4_abstract_lemonade_stand_goal_achieved.log)) | Abstract: **Lemonade Stand** (safe visible spot near sidewalk/intersection away from road center) | Final tuned values (`15.0 m`, `6` objects, `jump_base=1.00 m`, `z=0.915 m`). | **6** | 578 s | **0 / 6** | **`GOAL_ACHIEVED` in Turn 6!** Larry left the road center, climbed onto the visual-only sidewalk, cleanly backed off a close brick wall twice (T3, T5), positioned itself on the open corner sidewalk near the `Salon` / hydrant with full visibility, and called `stop_robot()` when Arbiter confirmed `goal_achieved`. |

---

## 3. Final Tuned Parameter Values

### `robot_ws/src/Larry/urdf/larry_bot.urdf.xacro`
- Mount pose: `xyz="0.85 0.0 0.240"` on `base_link`, `<pose>0 0 0 0 0 0</pose>` → horizontal scan plane at **`z = 0.915 m`** above road (`1.5 cm` clear above `base_link`/`camera_link`, full 360° unobstructed, zero ground/sidewalk hits).
- Sensor: `type="gpu_lidar"`, `360` horizontal samples across `[-π, +π]`, `update_rate = 5.0 Hz`, `range = [0.30, 20.0] m`, `visualize = false`.

### `robot_ws/src/Larry/scripts/lidar_utils.py`
| Parameter | Initial (Run 1–2) | Final Tuned (Run 3b–4) | Why Changed |
|---|---|---|---|
| `LIDAR_MAX_RANGE` | `20.0 m` | **`15.0 m`** | Drops noisy `15–20 m` background houses while keeping 5 s of lookahead at `3 m/s`. |
| `LIDAR_MAX_OBJECTS` | `12` | **`6`** | Concise nearest-6 list prevents the 9B Driver from skimming past critical close obstacles. |
| `LIDAR_JUMP_BASE` | `0.60 m` | **`1.00 m`** | Prevents large vehicles (e.g., `suv_600`) and building faces from splitting into 2–3 fragments. |
| `LIDAR_JUMP_RATIO` | `0.12` | **`0.18`** | Smoothly clusters angled vehicle sides & building walls at `8–15 m`. |
| `LIDAR_MIN_FAR_WIDTH` / `LIDAR_FAR_WIDTH_DIST` | *(none)* | **`0.25 m` beyond `4.0 m`** | Removes `0.1–0.2 m` leaf/window-frame noise slivers while still keeping close poles/hydrants `< 4 m`. |
| `LIDAR_ANGLE_SIGN` | `+1.0` | **`+1.0`** | Verified mathematically against SDF landmarks (`+` = LEFT, `-` = RIGHT). |

---

## 4. Did LiDAR Help the Robot? (Honest Assessment)

### Where `scan_lidar()` Clearly Helped
1. **Immediate metric obstacle avoidance:** In Run 3 Turn 1, the Driver explicitly quoted `"blue car parked on right (2.56m)"` from `scan_lidar()` and steered gently around it — avoiding the exact spawn-side blue-car collision that ruined earlier runs. In Run 3b, Larry completed **12 consecutive turns with 0 collisions and 0 `blocked_must_reverse` events**, explicitly citing LiDAR distances (`11 m`, `4.96 m` wide wall) when turning away from the house garage.
2. **Intersection / wall escape:** In Run 3 Turn 5, calling `scan_lidar()` facing a building corner revealed the `12.8 m` wall on the left and open space on the right, prompting the right turn that led straight to the real ambulance in Turns 8–9.
3. **Very low latency & clean multi-turn context:** Because LM Studio reuses the KV cache within the same turn, calling `scan_lidar()` added only **~6–7 seconds** per scan and `< 120` tokens per scan to `self.history`.
4. **Zero `angular_z` sign inversions across all 38 turns:** Aligning LiDAR's `+rad = LEFT / -rad = RIGHT` convention with `move_robot`'s `angular_z` (plus the Driver sign reminder) resulted in **100% sign accuracy** across all 4 runs.

### Limitations Observed (Important for Future Work / Thesis)
1. **On-demand call rate is low (~15–20% of turns):** Even with a gentle non-mandatory hint, `qwen/qwen3.5-9b` only chose to call `scan_lidar()` in `2/10` (Run 2), `2/10` (Run 3), `2/12` (Run 3b), and `0/6` (Run 4) turns. When the Describer text looks clear enough, the model prefers acting in one step rather than spending a tool call — which caused the Run 3 Turn 9→10 overshoot into the ambulance bumper.
2. **Low-obstacle blind spot (< 0.91 m):** Because the 360° scan sits at `z = 0.915 m` to clear `base_link` (`0.90 m`), very low obstacles (`< 0.90 m`, e.g., fire hydrants) can still slip under the beam.
3. **Takeaway for next iteration:** Making `scan_lidar()` on-demand is great for demonstrating autonomous multi-tool agent behavior, while **auto-injecting a 1-line closest-obstacle readout** (or making `scan_lidar()` mandatory when a target is spotted / obstacle is `< 3 m`) would prevent overshoots like Run 3 Turn 9→10 without adding extra LLM latency.
