#!/usr/bin/env python3
import base64
import json
import os
import threading
import time

import cv2
import httpx
import rclpy
from cv_bridge import CvBridge
from openai import BadRequestError, OpenAI
from rclpy.node import Node
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String

from robot_tools import (
    ROBOT_TOOLS,
    VALIDATOR_SYSTEM_PROMPT,
    ValidatorAssessment,
    build_lfm_command,
    validate_tool_call,
)

# ==============================================================================
# KONFIGURACJA POŁĄCZENIA
# Zmień LOCAL = False, ustaw REMOTE_BASE_URL / REMOTE_MODEL oraz zmienną
# środowiskową OPENAI_API_KEY, aby przełączyć się na zdalny serwer HTTPS.
# ==============================================================================
LOCAL = True

# Lokalny serwer Ollama (endpoint kompatybilny z OpenAI API pod /v1)
LOCAL_SERVER_ORIGIN = "http://192.168.100.18:11434"
LOCAL_BASE_URL = f"{LOCAL_SERVER_ORIGIN}/v1"
LOCAL_MODEL_BRAIN = "SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M"
LOCAL_MODEL_LFM = "lfm3-vl:2b"
LOCAL_MODEL_QWEN = "qwen3-vl:8b"

# Zdalny serwer HTTPS kompatybilny z OpenAI API (np. serwer uczelni / OpenAI)
REMOTE_BASE_URL = "https://api.openai.com/v1"
REMOTE_MODEL = "gpt-4o"
API_KEY_ENV_VAR = "OPENAI_API_KEY"

# Parametry próbkowania (Qwen3-VL-Thinking natywnie używa temp=1.0; dla modeli bez thinking możesz obniżyć do 0.2-0.3)
TEMPERATURE = 0.8
TOP_P = 0.95
PRESENCE_PENALTY = 1.0
MAX_TOKENS = 8192
REQUEST_TIMEOUT = 120.0


class AIBrainNode(Node):
    def __init__(self):
        super().__init__('ai_brain_node')

        self.is_local = bool(LOCAL)
        self.NUM_CTX = 16384
        self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
        self.ENABLE_THINKING = False
        self._checked_local_ctx = False

        if self.is_local:
            self.base_url = LOCAL_BASE_URL
            api_key = "ollama"
        else:
            self.base_url = REMOTE_BASE_URL
            api_key = os.environ.get(API_KEY_ENV_VAR, "").strip()
            if not api_key:
                raise RuntimeError(
                    f"Brak klucza API! Ustaw zmienną środowiskową {API_KEY_ENV_VAR} "
                    "przed uruchomieniem w trybie zdalnym (LOCAL=False)."
                )

        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=REQUEST_TIMEOUT)

        print("\n=== LARRY EJAJ ===")
        endpoint_label = f"LOCAL Ollama ({self.base_url})" if self.is_local else f"REMOTE HTTPS ({self.base_url})"
        print(f"Serwer: {endpoint_label}")
        user_goal = input("1. Podaj cel robota: ")

        if self.is_local:
            self.MODEL_TRANSLATOR = LOCAL_MODEL_BRAIN
            print(
                "\nDostępne modele wizyjne (LOCAL):\n"
                f"  1 - {LOCAL_MODEL_LFM} (LFM decyzyjny)\n"
                f"  2 - {LOCAL_MODEL_QWEN} (Qwen - narzędzia JSON + walidator)\n"
                f"  3 - {LOCAL_MODEL_LFM} (LFM ogólny - narzędzia JSON + walidator)"
            )

            model_choice = ""
            while model_choice not in ("1", "2", "3"):
                model_choice = input("2. Wybierz opcję (1, 2 lub 3): ").strip()

            if model_choice == "2":
                self.MODEL_VISION = LOCAL_MODEL_QWEN
                self.use_tools = True
            elif model_choice == "3":
                self.MODEL_VISION = LOCAL_MODEL_LFM
                self.use_tools = True
            else:
                self.MODEL_VISION = LOCAL_MODEL_LFM
                self.use_tools = False

            caps = self._fetch_local_capabilities(self.MODEL_VISION)
            self.supports_thinking = 'thinking' in caps
            self.supports_tools = 'tools' in caps

            if self.use_tools and not self.supports_tools:
                self.get_logger().warning(
                    f"Uwaga: model {self.MODEL_VISION} nie zgłasza 'tools' w capabilities ({caps})!"
                )
        else:
            self.MODEL_VISION = REMOTE_MODEL
            self.MODEL_TRANSLATOR = REMOTE_MODEL
            self.use_tools = True
            self.supports_thinking = False
            self.supports_tools = True
            print(f"Model zdalny (tłumaczenie + wizja + walidator): {self.MODEL_VISION}")

        if self.use_tools:
            self.system_prompt = (
                "You are the brain of a mobile robot on an obstacle course. "
                "The image comes from a camera mounted directly on top of the robot looking forward. "
                "Analyze each new camera frame together with the visual validator report and ALWAYS respond "
                "by calling either `move_robot` or `stop_robot`. "
                "Call `stop_robot` ONLY when the validator confirms 'goal_achieved' and you see the goal reached. "
                "If the validator reports 'blocked_must_reverse', reverse (negative linear_x) and turn away. "
                "If 'not_achieved_yet', explore or approach the target."
            )
        else:
            self.system_prompt = (
                "You are the brain of a mobile robot put on an obstacle course. "
                "Your task is to analyze the image and choose the best next move to reach the goal while avoiding obstacles. "
                "The image is gathered from a camera mounted directly on top of the robot."
            )

        self.raw_goal = ""
        self.strict_vision_prompt = self.setup_brain(user_goal)
        self.history = [{'role': 'system', 'content': self.system_prompt}]

        self.bridge = CvBridge()
        self.publisher_ = self.create_publisher(String, '/ai_command', 10)
        self.state_sub = self.create_subscription(String, '/robot_state', self.state_callback, 10)
        self.camera_sub = self.create_subscription(ROSImage, '/camera/image_raw', self.camera_callback, 10)

        self.latest_frame = None
        self.is_thinking = False
        self.mission_finished = False

        mode_name = "TOOLS (JSON) + VALIDATOR" if self.use_tools else "DISCRETE (1 słowo)"
        self.get_logger().info(
            f"Mózg gotowy [{self.MODEL_VISION} | {mode_name} | {endpoint_label}], "
            f"limit pamięci: {self.NUM_CTX} tokenów. "
            "Czekam na sygnał gotowości od sterownika..."
        )

    def _fetch_local_capabilities(self, model_name: str):
        try:
            resp = httpx.post(
                f"{LOCAL_SERVER_ORIGIN}/api/show",
                json={"model": model_name},
                timeout=5.0,
            )
            if resp.status_code == 200:
                return resp.json().get("capabilities") or []
        except Exception:
            pass
        return []

    def _unload_local_model(self, model_name: str):
        """Zwalnia model (np. Bielika) z VRAM na lokalnym serwerze Ollama."""
        try:
            httpx.post(
                f"{LOCAL_SERVER_ORIGIN}/api/generate",
                json={"model": model_name, "keep_alive": 0},
                timeout=10.0,
            )
        except Exception as e:
            self.get_logger().warning(f"Nie udało się wyładować modelu {model_name} z VRAM: {e}")

    def _check_local_context_length(self):
        if not self.is_local or self._checked_local_ctx:
            return
        self._checked_local_ctx = True
        try:
            resp = httpx.get(f"{LOCAL_SERVER_ORIGIN}/api/ps", timeout=5.0)
            if resp.status_code != 200:
                return
            for m in resp.json().get("models", []):
                if m.get("name") == self.MODEL_VISION or m.get("model") == self.MODEL_VISION:
                    ctx_len = m.get("context_length")
                    if isinstance(ctx_len, int) and ctx_len < self.NUM_CTX:
                        self.get_logger().warning(
                            f"Uwaga: Ollama załadowała {self.MODEL_VISION} z context_length={ctx_len} "
                            f"(zamiast {self.NUM_CTX}), ponieważ endpoint /v1 używa domyślnego kontekstu serwera. "
                            f"Automatycznie dostosowuję limit pamięci do {ctx_len} tokenów "
                            f"(ustaw OLLAMA_CONTEXT_LENGTH={self.NUM_CTX} na serwerze Ollama, aby zwiększyć limit)."
                        )
                        self.NUM_CTX = ctx_len
                        self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
                    break
        except Exception:
            pass

    def _local_extra_kwargs(self):
        """Parametry specyficzne dla lokalnej Ollamy; puste dla zdalnego OpenAI API."""
        if not self.is_local:
            return {}
        extra_body = {}
        if self.supports_thinking:
            extra_body["think"] = self.ENABLE_THINKING
        return {"extra_body": extra_body} if extra_body else {}

    @staticmethod
    def _build_image_user_message(text: str, img_b64: str):
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                },
            ],
        }

    def setup_brain(self, polish_goal: str):
        translator_label = "Bielik" if self.is_local else self.MODEL_TRANSLATOR
        print(f"\n{translator_label} tłumaczy...")

        brain_kwargs = {
            "model": self.MODEL_TRANSLATOR,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Przetłumacz polecenie na język angielski, jeśli to możliwe bez straty informacji uprość. "
                        "Pozbądź się zbędnych znaków, emocji czy emotek zawartych w poleceniu. "
                        'Zwróć tylko JSON z kluczem "vision_prompt".'
                    ),
                },
                {"role": "user", "content": polish_goal},
            ],
            "response_format": {"type": "json_object"},
        }
        if not self.is_local:
            brain_kwargs["temperature"] = 0.0

        brain_response = self.client.chat.completions.create(**brain_kwargs)
        raw_content = (brain_response.choices[0].message.content or "").strip()

        if self.is_local:
            self._unload_local_model(self.MODEL_TRANSLATOR)

        brain_data = json.loads(raw_content)
        self.raw_goal = brain_data["vision_prompt"].strip()

        if self.use_tools:
            final_prompt = (
                f"Goal: {self.raw_goal}. Inspect the current camera image and call `move_robot` "
                "with appropriate linear_x, angular_z, and duration, or call `stop_robot`."
            )
        else:
            final_prompt = (
                f"Goal: {self.raw_goal}. Output exactly one word: DRIVE, STOP, LEFT, RIGHT."
            )

        print("\n" + "=" * 50)
        print(f"[{translator_label.upper()}] CZYSTY CEL DLA WALIDATORA: '{self.raw_goal}'")
        print(f"[{translator_label.upper()}] PROMPT DLA MODELU:        '{final_prompt}'")
        print("=" * 50 + "\n")

        return final_prompt

    def camera_callback(self, msg):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def state_callback(self, msg):
        if msg.data == "STOPPED" and not self.is_thinking and not self.mission_finished:
            if self.latest_frame is not None:
                self.get_logger().info("Robot zatrzymany. Inicjuję analizę nowej klatki...")
                self.is_thinking = True

                thread = threading.Thread(
                    target=self.process_and_execute,
                    args=(self.latest_frame.copy(),),
                    daemon=True,
                )
                thread.start()
            else:
                self.get_logger().warning("Robot zatrzymany, ale brak ramki wideo!")

    def _chat_with_retry(self, kwargs: dict, expect_tools: bool = False, label: str = "MODEL", parse_fn=None):
        """Wywołuje chat.completions.create z ponowieniem, gdy model utnie odpowiedź (finish_reason=length) lub zwróci niepoprawny JSON / brak narzędzia."""
        attempts = [
            (kwargs.get("temperature", TEMPERATURE), kwargs.get("presence_penalty", PRESENCE_PENALTY)),
            (1.0, 1.4),
        ]
        last_resp = None
        for idx, (temp, pres_pen) in enumerate(attempts):
            call_kwargs = dict(kwargs)
            call_kwargs["temperature"] = temp
            call_kwargs["presence_penalty"] = pres_pen
            if idx > 0:
                self.get_logger().warning(
                    f"[{label}] Ponawiam próbę (temp={temp}, presence_penalty={pres_pen})..."
                )
            resp = self.client.chat.completions.create(**call_kwargs)
            last_resp = resp
            choice = resp.choices[0]
            msg = choice.message
            raw_content = (msg.content or "").strip()
            has_tools = bool(getattr(msg, "tool_calls", None))
            comp_tok = getattr(getattr(resp, "usage", None), "completion_tokens", None)

            if choice.finish_reason == "length":
                self.get_logger().warning(
                    f"[{label}] Przerwano na limicie tokenów (finish_reason=length, completion_tokens={comp_tok})."
                )
                continue

            if expect_tools:
                if has_tools:
                    return resp
                continue

            if raw_content:
                if parse_fn is None:
                    return resp
                try:
                    parse_fn(raw_content)
                    return resp
                except Exception as pe:
                    self.get_logger().warning(f"[{label}] Niepoprawny JSON ({pe}) — ponawiam...")
                    continue
        return last_resp

    def assess_current_frame(self, img_b64: str):
        """Bezstanowa ocena bieżącej klatki (3 stany) przez OpenAI-compatible API."""
        try:
            schema = ValidatorAssessment.model_json_schema()
            schema["additionalProperties"] = False

            validator_kwargs = {
                "model": self.MODEL_VISION,
                "messages": [
                    {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
                    self._build_image_user_message(
                        f"Exact goal to evaluate: {self.raw_goal}",
                        img_b64,
                    ),
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "validator_assessment",
                        "strict": True,
                        "schema": schema,
                    },
                },
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "presence_penalty": PRESENCE_PENALTY,
                "max_tokens": MAX_TOKENS,
                **self._local_extra_kwargs(),
            }

            try:
                response = self._chat_with_retry(
                    validator_kwargs,
                    expect_tools=False,
                    label="WALIDATOR",
                    parse_fn=ValidatorAssessment.model_validate_json,
                )
            except BadRequestError:
                # Fallback dla serwerów OpenAI-compatible nieobsługujących json_schema
                validator_kwargs["response_format"] = {"type": "json_object"}
                response = self._chat_with_retry(
                    validator_kwargs,
                    expect_tools=False,
                    label="WALIDATOR",
                    parse_fn=ValidatorAssessment.model_validate_json,
                )

            raw_json = (response.choices[0].message.content or "").strip()
            assessment = ValidatorAssessment.model_validate_json(raw_json)
            self.get_logger().info(f"[WALIDATOR] status={assessment.status} | {assessment.reason}")
            return assessment
        except Exception as e:
            self.get_logger().warning(f"[WALIDATOR] Błąd oceny klatki (pomijam): {e}")
            return None

    @staticmethod
    def _count_history_images(history) -> int:
        count = 0
        for msg in history:
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                count += sum(
                    1 for part in content if isinstance(part, dict) and part.get("type") == "image_url"
                )
        return count

    def cleanup_history(self, prompt_tokens: int, completion_tokens: int = 0):
        images_count = self._count_history_images(self.history)
        total_tokens = prompt_tokens + completion_tokens
        self.get_logger().info(
            f"[Pamięć] historia(prompt)={prompt_tokens} + gen={completion_tokens} "
            f"(razem={total_tokens}/{self.NUM_CTX} tokenów, obrazy w historii: {images_count})"
        )

        if prompt_tokens <= self.TOKEN_THRESHOLD:
            return

        # 1. Usuwamy paczkę 4 najstarszych obrazów naraz, żeby nie niszczyć KV cache co turę
        removed_images = 0
        for msg in self.history[1:]:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                new_content = []
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "image_url"
                        and removed_images < 4
                    ):
                        removed_images += 1
                        continue
                    new_content.append(part)
                msg["content"] = new_content
                if removed_images >= 4:
                    break

        if removed_images > 0:
            self.get_logger().warning(
                f"[Pamięć] Przekroczono próg {self.TOKEN_THRESHOLD} tokenów historii ({prompt_tokens}). "
                f"Usunięto {removed_images} najstarszych obrazów z historii."
            )
            return

        # 2. Jeśli nie ma już obrazów, usuwamy całą najstarszą turę (user + assistant + ewentualne tool)
        if len(self.history) > 4:
            end_idx = 2
            while end_idx < len(self.history) and self.history[end_idx].get("role") != "user":
                end_idx += 1

            if end_idx < len(self.history):
                del self.history[1:end_idx]
                self.get_logger().warning(
                    f"[Pamięć] Brak obrazów do usunięcia przy {prompt_tokens} tokenach historii. "
                    f"Usunięto najstarszą turę ({end_idx - 1} wpisów) z historii."
                )

    def process_and_execute(self, frame):
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            self.is_thinking = False
            return

        img_b64 = base64.b64encode(buffer.tobytes()).decode("ascii")

        # 1. Najpierw klatka trafia do bezstanowego walidatora (w trybie narzędziowym)
        prompt_for_turn = self.strict_vision_prompt
        if self.use_tools:
            assessment = self.assess_current_frame(img_b64)
            if assessment is not None:
                prompt_for_turn = (
                    f"{self.strict_vision_prompt}\n"
                    f"Validator assessment of current frame: "
                    f"status='{assessment.status}' - {assessment.reason}"
                )

        history_len_before = len(self.history)
        user_message = self._build_image_user_message(prompt_for_turn, img_b64)
        self.history.append(user_message)

        try:
            chat_kwargs = {
                "model": self.MODEL_VISION,
                "messages": self.history,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "presence_penalty": PRESENCE_PENALTY,
                "max_tokens": MAX_TOKENS,
                **self._local_extra_kwargs(),
            }

            if self.use_tools:
                chat_kwargs["tools"] = ROBOT_TOOLS

            # 2. Następnie klatka + podstawowy prompt + odpowiedź walidatora trafiają do głównego modelu
            vision_response = self._chat_with_retry(
                chat_kwargs,
                expect_tools=self.use_tools,
                label=self.MODEL_VISION,
            )
            self._check_local_context_length()

            usage = getattr(vision_response, "usage", None)
            prompt_tokens = (getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
            completion_tokens = (getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0

            message = vision_response.choices[0].message
            if self.use_tools and not getattr(message, "tool_calls", None):
                # Nie zaśmiecamy historii pustą turą asystenta bez wywołania narzędzia
                del self.history[history_len_before:]
                cmd_payload = self._handle_tool_response(message)
            else:
                assistant_msg = {"role": "assistant", "content": message.content or ""}
                if message.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": tc.type,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in message.tool_calls
                    ]
                self.history.append(assistant_msg)

                if self.use_tools:
                    cmd_payload = self._handle_tool_response(message)
                else:
                    cmd_payload = self._handle_discrete_response(message)

            self.cleanup_history(prompt_tokens, completion_tokens)

            msg = String()
            msg.data = json.dumps(cmd_payload)
            self.publisher_.publish(msg)

        except Exception as e:
            del self.history[history_len_before:]
            self.get_logger().error(f"API error: {e}")
            msg = String()
            msg.data = json.dumps({"action": "stop"})
            self.publisher_.publish(msg)

        finally:
            self.is_thinking = False

    def _handle_tool_response(self, message):
        tool_calls = getattr(message, "tool_calls", None)

        print("\n" + "-" * 50)
        if tool_calls:
            tool_call = tool_calls[0]
            func_name = tool_call.function.name
            raw_args = tool_call.function.arguments
            print(f"[{self.MODEL_VISION}] TOOL CALL: {func_name}({raw_args})")
            print("-" * 50)

            cmd_payload, tool_feedback, log_msg = validate_tool_call(func_name, raw_args)
            self.get_logger().info(log_msg)

            if func_name == "stop_robot" and cmd_payload.get("action") == "stop":
                self.mission_finished = True
                self.get_logger().info(
                    f"Misja zakończona przez {self.MODEL_VISION} (stop_robot). Wstrzymuję dalszą analizę."
                )

            self.history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_feedback,
            })

            # OpenAI API wymaga odpowiedzi dla każdego tool_call_id z wiadomości asystenta
            for extra_tc in tool_calls[1:]:
                self.history.append({
                    "role": "tool",
                    "tool_call_id": extra_tc.id,
                    "content": "Ignored: only one tool call is executed per turn.",
                })

            return cmd_payload

        raw_text = (message.content or "").strip()
        print(f"[{self.MODEL_VISION}] BRAK TOOL CALL! Tekst: '{raw_text}'")
        print("-" * 50)
        self.get_logger().warning(f"{self.MODEL_VISION} nie wywołał żadnego narzędzia – zatrzymuję robota.")
        return {"action": "stop"}

    def _handle_discrete_response(self, message):
        raw_output = (message.content or "").strip().upper()
        print("\n" + "-" * 50)
        print(f"[{self.MODEL_VISION}] RAW OUTPUT: '{raw_output}'")
        print("-" * 50)

        cmd_payload, decision = build_lfm_command(raw_output)
        self.get_logger().info(f"[DISCRETE] Decyzja: {decision} -> {cmd_payload}")
        return cmd_payload


def main(args=None):
    rclpy.init(args=args)
    node = AIBrainNode()

    timeout = time.time() + 2.0
    while node.latest_frame is None and time.time() < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)

    msg = String()
    msg.data = json.dumps({"action": "stop"})
    node.publisher_.publish(msg)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
