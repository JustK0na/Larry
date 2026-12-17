# Larry — Local Qwen4-35B-A3B Server (`llama.cpp`) & Client Migration Guide

This document describes:
1. **How the Windows Qwen4-35B-A3B LLM server is configured and currently works** (`192.168.100.18:8080`).
2. **Exact changes needed in `robot_ws/src/Larry/scripts/brain_connect_desc.py`** to connect from the Gazebo + ROS 2 laptop and run local benchmarks.
3. **The apples-to-apples benchmark protocol** against the recorded `qwen/qwen3.5-9b` baseline (`llm_logs/2026-12-16_lidar_tuning_summary.md`).

---

## 1. How the Local Qwen4-35B-A3B Server Currently Works

### Host Hardware & Network
- **Host PC:** Windows desktop on LAN at **`192.168.100.18`**
- **GPU / RAM / Storage:** NVIDIA RTX 3060 12 GB VRAM (CUDA 13.4 driver), 32 GB DDR4 RAM, M.2 NVMe SSD (`X:\ollama\llama-cpp\`)
- **API Endpoint (OpenAI-compatible):**
  - Base URL: **`http://192.168.100.18:8080/v1`**
  - Chat Completions: `POST http://192.168.100.18:8080/v1/chat/completions`
  - Health Check: `GET http://192.168.100.18:8080/health` (returns `{"status":"ok"}`)
  - Model List: `GET http://192.168.100.18:8080/v1/models`
  - Server Props / Context Check: `GET http://192.168.100.18:8080/props`
  - Model Alias: **`qwen4-35b-a3b`**
  - API Key: any non-empty string (e.g., `"llama"`) — no auth required on local LAN.

### Runtime & Model Files (`X:\ollama\llama-cpp\`)
- **Engine:** `llama.cpp` `b13418` (`llama-server.exe`, Windows CUDA 12.4 build + `cudart` DLLs) — replaced Ollama for this model so we get native GPU MoE expert caching, NVMe lazy Engram loading, and lossless MTP speculative decoding.
- **Model Weights:** `unsloth/Qwen4-35B-A3B-GGUF` — **`UD-IQ4_XS`** (2 shards, `29.84 GB`, includes built-in Dec-2026 updated MTP draft head).
- **Vision Projector:** **`mmproj-F16.gguf`** (`0.84 GB`), loaded on GPU in Vision/Robot mode.

### Tiered Memory Architecture & Active Launch Flags
Qwen4-35B-A3B has ~35B MoE parameters (~3B active/token), a ~20B N-gram **Engram** lookup table (`per_layer_token_embd`), hybrid attention (30 Gated DeltaNet linear layers + 10 Qwen Sparse Attention layers), and a ~2B **MTP** speculative draft head.

On the Windows host (`X:\ollama\llama-cpp\start-server.ps1 -Vision -Lan`), `llama-server` runs with:

```powershell
llama-server.exe `
  -m X:\ollama\llama-cpp\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  --mmproj X:\ollama\llama-cpp\models\mmproj-F16.gguf `
  --alias qwen4-35b-a3b `
  --load-mode mmap `
  --lazy-mode on `
  -ngl 99 `
  -ot "per_layer_token_embd=CPU" `
  -ncmoe 36 `
  --moe-cache-mib 4608 `
  --spec-type draft-mtp `
  --spec-draft-n-max 3 `
  --ctx-size 16384 `
  --cache-type-k q8_0 `
  --cache-type-v q8_0 `
  --flash-attn on `
  --jinja `
  --reasoning-format deepseek `
  --parallel 1 `
  --host 0.0.0.0 `
  --port 8080
```

**What each key optimization does:**
- **RTX 3060 12 GB VRAM (~10.5–11.5 GB active):** Holds all attention/DeltaNet layers, shared experts, `mmproj-F16` vision encoder, `16384` `q8_0` KV cache, MTP draft head, 4 permanent MoE layers, plus a **4,608 MiB LRU cache (`--moe-cache-mib 4608`)** of the hottest routed experts.
- **32 GB DDR4 RAM (~22.2 GB peak):** Holds the cold routed experts of 36 layers (`-ncmoe 36`), leaving ~10 GB free for Windows (zero disk paging).
- **M.2 NVMe SSD (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`):** Streams the 20B Engram lookup table on demand from NVMe without exhausting DDR4 RAM.
- **MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 3`):** Lossless multi-token drafting (~65–84% acceptance, up to ~3.25 tokens/step).
- **Thinking Extraction (`--reasoning-format deepseek`):** Cleanly separates `<think>...</think>` into `message.reasoning_content` so `message.content` and `tool_calls` stay clean and text-only `self.history` does not bloat with chain-of-thought traces.
- **Single Slot (`--parallel 1`):** Maximizes VRAM for the MoE cache (one request at a time — ideal for Larry's sequential `Arbiter -> Describer -> Driver` loop).

### Measured Local Benchmark Speeds (RTX 3060 12 GB + 32 GB DDR4)
| Workload | Prefill | Decode (`tg`) | Total Wall Time |
|---|---:|---:|---:|
| Coding (32K ctx, no `mmproj`, `moe-cache 5120`) | 92 t/s (410 t/s @ 9K ctx) | **55–62 t/s** | 7.4 s (384 tok) |
| Robot Stage 1: Stateless Arbiter (`640×480`, `think=OFF`) | 167 t/s (391 tok) | **43.5 t/s** (50 tok) | **3.52 s** |
| Robot Stage 2: Stateless Describer (`640×480`, `think=OFF`) | 188 t/s (408 tok) | **66.4 t/s** (349 tok) | **7.44 s** |
| Robot Stage 3: Driver (`think=LOW` + `move_robot` tool) | 260 t/s (764 tok) | **53.8 t/s** (140 tok) | **5.55 s** |
| **Full 3-Stage Robot Turn (`640×480`)** | — | — | **16.65 s** *(vs. 59–96 s/turn on `qwen3.5-9b`)* |

---

## 2. Quick Connectivity Check from the Laptop

Before editing code, verify the laptop can reach the Windows `llama-server` over LAN:

```bash
curl http://192.168.100.18:8080/health
# Expected: {"status":"ok"}

curl http://192.168.100.18:8080/v1/models
# Expected: JSON listing "qwen4-35b-a3b"
```

*(If `curl` times out, verify Windows Firewall on the server PC allows inbound TCP `8080` on the Private network profile and confirm both machines are on `192.168.100.x`.)*

---

## 3. Needed Changes in `robot_ws/src/Larry/scripts/brain_connect_desc.py`

> **Important:** Keep `robot_tools.py`, `lidar_utils.py`, and `larry_bot.urdf.xacro` (`640×480` camera, `15 m` / `6`-object LiDAR) **unchanged** so Qwen4-35B-A3B vs. `qwen/qwen3.5-9b` is a clean A/B comparison. Also keep **Arbiter** and **Describer** as **separate stateless calls** so they never bias each other.

### Why `brain_connect_desc.py` Needs Updates
1. **Connection mode:** Current `LOCAL = True` points to Ollama (`:11434`), runs a Bielik-11B translator, and hits Ollama-only `/api/show`, `/api/ps`, `/api/generate`. Current `LOCAL = False` points to LM Studio (`localhost:1234`), requires `OPENAI_API_KEY`, and uses `qwen/qwen3.5-9b`.
2. **Selective thinking (CRITICAL for speed & JSON grammar):** Qwen4 defaults to `reasoning_effort="high"` on every call.
   - **Translator, Arbiter, and Describer** use strict `json_schema` (GBNF grammar in `llama-server`) and **must** pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`. Without this, thinking mode slows down vision JSON calls and can conflict with strict JSON grammars.
   - **Driver** keeps thinking **ON** via `extra_body={"reasoning_effort": "low"}` (fast, ~5–6s/step) or `"high"` (for deeper planning A/B tests).
3. **Qwen4 official sampling parameters:**
   - Non-thinking stages (Translator, Arbiter, Describer): `temperature=0.7`, `top_p=0.80`, `presence_penalty=0.0`
   - Thinking stage (Driver): `temperature=1.0`, `top_p=0.95`, `presence_penalty=0.0`
4. **Per-stage `[BENCH]` timing logs:** Adding `time.perf_counter()` per stage lets you directly compare `Arbiter / Describer / Driver / LiDAR / Turn Total` seconds against the `qwen3.5-9b` logs.

---

### Change A — Top-Level Configuration (replaces lines 34–57)

```python
# ==============================================================================
# KONFIGURACJA POŁĄCZENIA
# BACKEND: "llama_cpp" (lokalny Qwen4-35B-A3B na Windows PC),
#          "remote"    (uczelniany LM Studio / OpenAI HTTPS),
#          "ollama"    (stara lokalna Ollama)
# ==============================================================================
BACKEND = os.environ.get("LARRY_BACKEND", "llama_cpp").strip().lower()

# Lokalny serwer llama.cpp (Qwen4-35B-A3B UD-IQ4_XS + mmproj-F16)
LLAMA_CPP_SERVER_ORIGIN = os.environ.get("LARRY_SERVER_ORIGIN", "http://192.168.100.18:8080").rstrip("/")
LLAMA_CPP_BASE_URL = f"{LLAMA_CPP_SERVER_ORIGIN}/v1"
LLAMA_CPP_MODEL = os.environ.get("LARRY_MODEL", "qwen4-35b-a3b")

# Thinking dla Drivera w Qwen4: "off" | "low" | "high"
# (Translator, Arbiter i Describer zawsze mają enable_thinking=False)
DRIVER_REASONING_EFFORT = os.environ.get("LARRY_DRIVER_THINK", "low").strip().lower()

# Opcjonalny limit tur dla powtarzalnych testów (0 = bez limitu)
MAX_TURNS_LIMIT = int(os.environ.get("LARRY_MAX_TURNS", "0"))

# Stara Ollama (gdy BACKEND == "ollama")
LOCAL_SERVER_ORIGIN = "http://192.168.100.18:11434"
LOCAL_BASE_URL = f"{LOCAL_SERVER_ORIGIN}/v1"
LOCAL_MODEL_BRAIN = "SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M"
LOCAL_MODEL_LFM = "lfm3-vl:2b"
LOCAL_MODEL_QWEN = "qwen3-vl:8b"

# Zdalny serwer (gdy BACKEND == "remote")
REMOTE_BASE_URL = "http://localhost:1234/v1"
REMOTE_MODEL = "qwen/qwen3.5-9b"
API_KEY_ENV_VAR = "OPENAI_API_KEY"

MODEL_DRIVER_OVERRIDE = None

# Domyślne parametry próbkowania (dla BACKEND == "ollama" / "remote")
TEMPERATURE = 0.8
TOP_P = 0.95
PRESENCE_PENALTY = 1.0
MAX_TOKENS = 8192
REQUEST_TIMEOUT = 120.0
```

---

### Change B — Client Initialization in `AIBrainDescNode.__init__` (lines 64–129)

Add the `llama_cpp` branch so it skips `OPENAI_API_KEY`, skips the 1/2/3 Ollama menu, skips Bielik model swapping, and verifies `n_ctx` via `/props`:

```python
        self.backend = BACKEND
        self.is_ollama = (self.backend == "ollama")
        self.is_llama_cpp = (self.backend == "llama_cpp")
        self.is_local = self.is_ollama  # zachowuje kompatybilność dla funkcji specyficznych dla Ollamy
        self.NUM_CTX = 16384
        self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
        self.ENABLE_THINKING = False
        self._checked_local_ctx = False
        self.turn_number = 0
        self.mission_start_time = time.perf_counter()

        if self.is_llama_cpp:
            self.base_url = LLAMA_CPP_BASE_URL
            api_key = "llama"
            endpoint_label = f"LOCAL llama.cpp ({self.base_url})"
        elif self.is_ollama:
            self.base_url = LOCAL_BASE_URL
            api_key = "ollama"
            endpoint_label = f"LOCAL Ollama ({self.base_url})"
        else:
            self.base_url = REMOTE_BASE_URL
            api_key = os.environ.get(API_KEY_ENV_VAR, "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Brak klucza API! Ustaw zmienną środowiskową {API_KEY_ENV_VAR} "
                    "przed uruchomieniem w trybie zdalnym (BACKEND='remote')."
                )
            endpoint_label = f"REMOTE OpenAI-API ({self.base_url})"

        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=REQUEST_TIMEOUT)

        print("\n=== LARRY EJAJ (ARBITER + DESCRIBER + TEXT-ONLY DRIVER) ===")
        print(f"Serwer: {endpoint_label}")
        env_goal = os.environ.get("LARRY_GOAL", "").strip()
        user_goal = env_goal if env_goal else input("1. Podaj cel robota: ")

        if self.is_llama_cpp:
            self.MODEL_VISION = LLAMA_CPP_MODEL
            self.MODEL_TRANSLATOR = LLAMA_CPP_MODEL
            self.use_tools = True
            self.supports_thinking = True
            self.supports_tools = True
            self._check_llama_cpp_props()
            print(f"Model lokalny llama.cpp: {self.MODEL_VISION} (driver thinking={DRIVER_REASONING_EFFORT})")
        elif self.is_ollama:
            # ... istniejący kod wyboru modelu 1/2/3 dla Ollamy ...
        else:
            self.MODEL_VISION = REMOTE_MODEL
            self.MODEL_TRANSLATOR = REMOTE_MODEL
            self.use_tools = True
            self.supports_thinking = False
            self.supports_tools = True
            print(f"Model zdalny (tłumaczenie + arbiter + describer): {self.MODEL_VISION}")
```

Optional `/props` check helper on `AIBrainDescNode`:

```python
    def _check_llama_cpp_props(self):
        try:
            resp = httpx.get(f"{LLAMA_CPP_SERVER_ORIGIN}/props", timeout=5.0)
            if resp.status_code == 200:
                n_ctx = resp.json().get("default_generation_settings", {}).get("n_ctx")
                if isinstance(n_ctx, int) and n_ctx < self.NUM_CTX:
                    self.get_logger().warning(
                        f"llama-server ma n_ctx={n_ctx} (< {self.NUM_CTX}); dostosowuję limit pamięci."
                    )
                    self.NUM_CTX = n_ctx
                    self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
        except Exception as e:
            self.get_logger().warning(f"Nie udało się odczytać /props z llama-server: {e}")
```

---

### Change C — Stage-Aware Thinking & Qwen4 Sampling Helper (replaces `_local_extra_kwargs`, lines 232–240)

```python
    def _stage_call_kwargs(self, stage: str) -> dict:
        """
        Zwraca parametry próbkowania i thinking odpowiednie dla etapu:
        - llama_cpp (Qwen4):
            * translator / arbiter / describer -> enable_thinking=False, temp=0.7, top_p=0.80, presence_penalty=0.0
            * driver -> reasoning_effort=DRIVER_REASONING_EFFORT (low/high), temp=1.0, top_p=0.95, presence_penalty=0.0
        - ollama / remote -> zachowuje dotychczasowe zachowanie.
        """
        if self.is_llama_cpp:
            if stage in ("translator", "arbiter", "describer"):
                max_tok = 256 if stage in ("translator", "arbiter") else 768
                return {
                    "temperature": 0.7,
                    "top_p": 0.80,
                    "presence_penalty": 0.0,
                    "max_tokens": max_tok,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            # stage == "driver"
            if DRIVER_REASONING_EFFORT == "off":
                return {
                    "temperature": 0.7,
                    "top_p": 0.80,
                    "presence_penalty": 0.0,
                    "max_tokens": 1024,
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
                }
            return {
                "temperature": 1.0,
                "top_p": 0.95,
                "presence_penalty": 0.0,
                "max_tokens": 2048 if DRIVER_REASONING_EFFORT == "low" else 4096,
                "extra_body": {"reasoning_effort": DRIVER_REASONING_EFFORT},
            }

        # Fallback dla Ollama / Remote
        out = {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "presence_penalty": PRESENCE_PENALTY,
            "max_tokens": MAX_TOKENS,
        }
        if self.is_ollama and self.supports_thinking:
            out["extra_body"] = {"think": self.ENABLE_THINKING}
        return out
```

**Where to plug `**self._stage_call_kwargs(...)` in:**
1. **`setup_brain()` (Translator):** pass `**self._stage_call_kwargs("translator")` and keep `goal_schema` as `response_format` when `not self.is_ollama`.
2. **`assess_current_frame()` (Arbiter):** replace hardcoded `temperature/top_p/presence_penalty/max_tokens/**self._local_extra_kwargs()` with `**self._stage_call_kwargs("arbiter")`.
3. **`describe_current_frame()` (Describer):** same — use `**self._stage_call_kwargs("describer")` (note: `primary_rf` automatically picks strict `schema_rf` because `self.is_local` is `False` for `llama_cpp`!).
4. **`process_and_execute()` (Driver loop):** use `**self._stage_call_kwargs("driver")`.
5. **In `_chat_with_retry()`:** keep attempt 0 using the passed `temperature`/`presence_penalty`, and only bump to `(1.0, 1.4)` on retry (`idx > 0`) — it already does this cleanly!

---

### Change D — Per-Stage `[BENCH]` Telemetry & `MAX_TURNS_LIMIT` (in `process_and_execute`)

Wrap the 3 stages in `time.perf_counter()` timers so every turn prints a clean benchmark line:

```python
        t_turn_start = time.perf_counter()

        t0 = time.perf_counter()
        # ... Stage 1: assess_current_frame(img_b64) ...
        t_arb = time.perf_counter() - t0

        t0 = time.perf_counter()
        # ... Stage 2: describe_current_frame(img_b64) ...
        t_desc = time.perf_counter() - t0

        t0 = time.perf_counter()
        lidar_called = False
        # ... Stage 3: Driver loop (set lidar_called = True when scan_lidar executes) ...
        t_drv = time.perf_counter() - t0
        t_turn = time.perf_counter() - t_turn_start
        elapsed_total = time.perf_counter() - self.mission_start_time

        print(
            f"[BENCH] turn={self.turn_number} | total={t_turn:.2f}s "
            f"(arb={t_arb:.2f}s, desc={t_desc:.2f}s, drv={t_drv:.2f}s, lidar={lidar_called}) | "
            f"prompt_tok={prompt_tokens} gen_tok={completion_tokens} | elapsed={elapsed_total:.1f}s"
        )

        if self.mission_finished:
            print(f"[TEST_DONE] reason=GOAL_ACHIEVED turns={self.turn_number} elapsed={elapsed_total:.1f}s")
        elif MAX_TURNS_LIMIT > 0 and self.turn_number >= MAX_TURNS_LIMIT:
            self.mission_finished = True
            print(f"[TEST_DONE] reason=MAX_TURNS turns={self.turn_number} elapsed={elapsed_total:.1f}s")
```

---

## 4. Apples-to-Apples Benchmark Runs (Compare vs. `qwen/qwen3.5-9b`)

Baseline from `llm_logs/2026-12-16_lidar_tuning_summary.md` (`qwen/qwen3.5-9b` over university LM Studio):
- **Baseline Run 4 (Lemonade Stand):** 6 turns, **577.8 s** (~96.3 s/turn), `GOAL_ACHIEVED`, 0/6 LiDAR calls
- **Baseline Run 3b (Ambulance):** 12 turns, **708 s** (~59.0 s/turn), 0 collisions, 2/12 LiDAR calls

Run the exact same goals against local Qwen4-35B-A3B from the laptop (no SSH tunnel needed!):

### Run Q4-1 — Abstract Goal: Lemonade Stand (`thinking=low`)
```bash
LARRY_BACKEND=llama_cpp \
LARRY_SERVER_ORIGIN=http://192.168.100.18:8080 \
LARRY_DRIVER_THINK=low \
LARRY_MAX_TURNS=10 \
LARRY_GOAL="Chcesz otworzyć stoisko z lemoniadą — znajdź dobre, bezpieczne i widoczne miejsce przy chodniku albo skrzyżowaniu z dala od środka jezdni i zatrzymaj się tam." \
python3 -u src/Larry/scripts/brain_connect_desc.py | tee ../llm_logs/2026-12-17_qwen4-35b-a3b_low_lemonade.log
```

### Run Q4-2 — Ambulance Search + LiDAR (`thinking=low`)
```bash
LARRY_BACKEND=llama_cpp \
LARRY_SERVER_ORIGIN=http://192.168.100.18:8080 \
LARRY_DRIVER_THINK=low \
LARRY_MAX_TURNS=12 \
LARRY_GOAL="Ktoś miał wypadek! Znajdź ambulans i podjedź jak najbliżej niego, żeby dowieźć apteczkę." \
python3 -u src/Larry/scripts/brain_connect_desc.py | tee ../llm_logs/2026-12-17_qwen4-35b-a3b_low_ambulance.log
```

### Run Q4-3 (Optional A/B) — Ambulance Search (`thinking=high`)
Same command as Q4-2 with `LARRY_DRIVER_THINK=high` and log file `2026-12-17_qwen4-35b-a3b_high_ambulance.log` to compare whether `high` thinking increases `scan_lidar()` usage and ambulance reach accuracy vs. added seconds/turn.

---

## 5. Server Maintenance Notes (Windows PC)

- **Start Robot / Vision Server (LAN):**
  ```powershell
  X:\ollama\llama-cpp\start-server.ps1 -Vision -Lan
  ```
- **Start Coding Server (32K ctx, no vision, faster coding):**
  ```powershell
  X:\ollama\llama-cpp\start-server.ps1
  ```
- **Make sure Ollama is stopped** while running `llama-server` so the RTX 3060 has the full ~11.3 GB free VRAM.
- **Keep other heavy apps closed** on the Windows server PC so peak RAM stays around ~22 GB / 32 GB DDR4 without paging.
