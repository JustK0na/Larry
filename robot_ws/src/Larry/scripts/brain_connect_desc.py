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
    DESCRIBER_SYSTEM_PROMPT,
    ROBOT_TOOLS,
    VALIDATOR_SYSTEM_PROMPT,
    SceneDescription,
    ValidatorAssessment,
    build_lfm_command,
    format_scene_description,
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

# Opcjonalny osobny model tekstowy do sterowania (None = używa tego samego co MODEL_VISION,
# dzięki czemu na lokalnej Ollamie nie ma przeładowywania VRAM między turami)
MODEL_DRIVER_OVERRIDE = None


class AIBrainDescNode(Node):
    def __init__(self):
        super().__init__('ai_brain_desc_node')

        self.is_local = bool(LOCAL)
        self.NUM_CTX = 16384
        self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
        self.ENABLE_THINKING = False
        self._checked_local_ctx = False
        self.turn_number = 0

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

        self.client = OpenAI(base_url=self.base_url, api_key=api_key)

        print("\n=== LARRY EJAJ (ARBITER + DESCRIBER + TEXT-ONLY DRIVER) ===")
        endpoint_label = f"LOCAL Ollama ({self.base_url})" if self.is_local else f"REMOTE HTTPS ({self.base_url})"
        print(f"Serwer: {endpoint_label}")
        user_goal = input("1. Podaj cel robota: ")

        if self.is_local:
            self.MODEL_TRANSLATOR = LOCAL_MODEL_BRAIN
            print(
                "\nDostępne modele wizyjne (LOCAL):\n"
                f"  1 - {LOCAL_MODEL_LFM} (LFM decyzyjny - 1 słowo)\n"
                f"  2 - {LOCAL_MODEL_QWEN} (Qwen - Arbiter + Describer + narzędzia JSON)\n"
                f"  3 - {LOCAL_MODEL_LFM} (LFM ogólny - Arbiter + Describer + narzędzia JSON)"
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
            print(f"Model zdalny (tłumaczenie + arbiter + describer): {self.MODEL_VISION}")

        self.MODEL_DRIVER = MODEL_DRIVER_OVERRIDE or self.MODEL_VISION

        if self.use_tools:
            self.system_prompt = (
                "You are the text-only navigation planner of a mobile robot driving in an outdoor environment. "
                "You do NOT receive raw camera images directly. Instead, on every turn you receive:\n"
                "1. An [ARBITER] verdict ('goal_achieved', 'blocked_must_reverse', or 'not_achieved_yet').\n"
                "2. A detailed [SCENE DESCRIPTION] from a dedicated visual describer (Target status, Left, Center ahead, "
                "Right, and Drivable path with approximate distances in meters).\n"
                "Use the current report together with your text conversation history of previous turns and executed "
                "actions to track progress, avoid repeating failed moves, and navigate smoothly.\n"
                "ALWAYS respond by calling either `move_robot` or `stop_robot`.\n"
                "- Call `stop_robot` ONLY when the arbiter confirms 'goal_achieved' AND the scene description confirms "
                "the robot has reached the target.\n"
                "- If the arbiter reports 'blocked_must_reverse' (or hazards are directly blocking the front), "
                "reverse (negative linear_x) and turn away.\n"
                "- If 'not_achieved_yet', steer toward the target if visible, or explore systematically along drivable roads."
            )
        else:
            self.system_prompt = (
                "You are the text-only navigation brain of a mobile robot. "
                "Based on the scene description and your text history, output the best next discrete move."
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

        mode_name = "ARBITER + DESCRIBER + TEXT TOOLS" if self.use_tools else "DESCRIBER + DISCRETE (1 słowo)"
        self.get_logger().info(
            f"Mózg gotowy [vision={self.MODEL_VISION} | driver={self.MODEL_DRIVER} | {mode_name} | {endpoint_label}], "
            f"limit pamięci: {self.NUM_CTX} tokenów. Czekam na sygnał gotowości od sterownika..."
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
                if m.get("name") == self.MODEL_DRIVER or m.get("model") == self.MODEL_DRIVER:
                    ctx_len = m.get("context_length")
                    if isinstance(ctx_len, int) and ctx_len < self.NUM_CTX:
                        self.get_logger().warning(
                            f"Uwaga: Ollama załadowała {self.MODEL_DRIVER} z context_length={ctx_len} "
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
                f"Goal: {self.raw_goal}. Read the arbiter verdict and scene description below, "
                "then call `move_robot` or `stop_robot`."
            )
        else:
            final_prompt = (
                f"Goal: {self.raw_goal}. Read the scene description below and output exactly one word: "
                "DRIVE, STOP, LEFT, RIGHT."
            )

        print("\n" + "=" * 50)
        print(f"[{translator_label.upper()}] CZYSTY CEL:        '{self.raw_goal}'")
        print(f"[{translator_label.upper()}] PROMPT STEROWNIKA: '{final_prompt}'")
        print("=" * 50 + "\n")

        return final_prompt

    def camera_callback(self, msg):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def state_callback(self, msg):
        if msg.data == "STOPPED" and not self.is_thinking and not self.mission_finished:
            if self.latest_frame is not None:
                self.get_logger().info("Robot zatrzymany. Inicjuję analizę nowej klatki (Arbiter -> Describer -> Driver)...")
                self.is_thinking = True

                thread = threading.Thread(
                    target=self.process_and_execute,
                    args=(self.latest_frame.copy(),),
                    daemon=True,
                )
                thread.start()
            else:
                self.get_logger().warning("Robot zatrzymany, ale brak ramki wideo!")

    def assess_current_frame(self, img_b64: str):
        """Etap 1: Bezstanowa ocena bieżącej klatki (Arbiter - 3 stany)."""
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
                "temperature": 0.1,
                "max_tokens": 3272,
                **self._local_extra_kwargs(),
            }

            try:
                response = self.client.chat.completions.create(**validator_kwargs)
            except BadRequestError:
                validator_kwargs["response_format"] = {"type": "json_object"}
                response = self.client.chat.completions.create(**validator_kwargs)

            raw_json = (response.choices[0].message.content or "").strip()
            assessment = ValidatorAssessment.model_validate_json(raw_json)
            self.get_logger().info(f"[ARBITER] status={assessment.status} | {assessment.reason}")
            return assessment
        except Exception as e:
            self.get_logger().warning(f"[ARBITER] Błąd oceny klatki (pomijam): {e}")
            return None

    def describe_current_frame(self, img_b64: str):
        """Etap 2: Bezstanowy opis szczegółowy bieżącej klatki (Describer - analogiczny do Arbitra)."""
        try:
            describer_kwargs = {
                "model": self.MODEL_VISION,
                "messages": [
                    {"role": "system", "content": DESCRIBER_SYSTEM_PROMPT},
                    self._build_image_user_message(
                        f"Exact robot goal: {self.raw_goal}\nDescribe this camera frame concisely in JSON.",
                        img_b64,
                    ),
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_tokens": 3272,
                **self._local_extra_kwargs(),
            }

            response = self.client.chat.completions.create(**describer_kwargs)

            raw_json = (response.choices[0].message.content or "").strip()
            description = SceneDescription.model_validate_json(raw_json)
            formatted = format_scene_description(description)
            self.get_logger().info(f"[DESCRIBER]\n{formatted}")
            return description
        except Exception as e:
            self.get_logger().warning(f"[DESCRIBER] Błąd opisu klatki (pomijam): {e}")
            return None

    def cleanup_history(self, total_tokens: int):
        user_turns = sum(1 for msg in self.history if isinstance(msg, dict) and msg.get("role") == "user")
        self.get_logger().info(
            f"[Pamięć (tylko tekst)] Zużyto {total_tokens}/{self.NUM_CTX} tokenów (tury w historii: {user_turns})"
        )

        if total_tokens <= self.TOKEN_THRESHOLD:
            return

        # Historia nie zawiera obrazów — przy przekroczeniu progu usuwamy 4 najstarsze tury naraz
        removed_turns = 0
        while removed_turns < 4 and len(self.history) > 4:
            end_idx = 2
            while end_idx < len(self.history) and self.history[end_idx].get("role") != "user":
                end_idx += 1
            if end_idx >= len(self.history):
                break
            del self.history[1:end_idx]
            removed_turns += 1

        if removed_turns > 0:
            self.get_logger().warning(
                f"[Pamięć] Przekroczono próg {self.TOKEN_THRESHOLD} tokenów ({total_tokens}). "
                f"Usunięto {removed_turns} najstarszych tur tekstowych z historii."
            )

    def process_and_execute(self, frame):
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            self.is_thinking = False
            return

        img_b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
        self.turn_number += 1

        # 1. Etap 1: Bezstanowy Arbiter (w trybie narzędziowym)
        sections = [f"Turn: {self.turn_number}", self.strict_vision_prompt]
        if self.use_tools:
            assessment = self.assess_current_frame(img_b64)
            if assessment is not None:
                sections.append(
                    f"[ARBITER] status='{assessment.status}' - {assessment.reason}"
                )

        # 2. Etap 2: Bezstanowy Describer na tej samej klatce (bez historii)
        description = self.describe_current_frame(img_b64)
        if description is not None:
            sections.append(f"[SCENE DESCRIPTION]\n{format_scene_description(description)}")
        else:
            sections.append("[SCENE DESCRIPTION]\nUnavailable this turn (describer error).")

        prompt_for_turn = "\n\n".join(sections)

        # 3. Etap 3: Główny model sterujący dostaje WYŁĄCZNIE tekst (zero obrazów w historii!)
        history_len_before = len(self.history)
        user_message = {
            "role": "user",
            "content": prompt_for_turn,
        }
        self.history.append(user_message)

        try:
            chat_kwargs = {
                "model": self.MODEL_DRIVER,
                "messages": self.history,
                "temperature": 0.35,
                "max_tokens": 3272,
                **self._local_extra_kwargs(),
            }

            if self.use_tools:
                chat_kwargs["tools"] = ROBOT_TOOLS

            driver_response = self.client.chat.completions.create(**chat_kwargs)
            self._check_local_context_length()

            usage = getattr(driver_response, "usage", None)
            if usage is not None:
                total_tokens = usage.total_tokens or (
                    (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
                )
            else:
                total_tokens = 0

            message = driver_response.choices[0].message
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

            self.cleanup_history(total_tokens)

            msg = String()
            msg.data = json.dumps(cmd_payload)
            self.publisher_.publish(msg)

        except Exception as e:
            del self.history[history_len_before:]
            self.get_logger().error(f"API error: {e}")

        finally:
            self.is_thinking = False

    def _handle_tool_response(self, message):
        tool_calls = getattr(message, "tool_calls", None)

        print("\n" + "-" * 50)
        if tool_calls:
            tool_call = tool_calls[0]
            func_name = tool_call.function.name
            raw_args = tool_call.function.arguments
            print(f"[{self.MODEL_DRIVER}] TOOL CALL: {func_name}({raw_args})")
            print("-" * 50)

            cmd_payload, tool_feedback, log_msg = validate_tool_call(func_name, raw_args)
            self.get_logger().info(log_msg)

            if func_name == "stop_robot" and cmd_payload.get("action") == "stop":
                self.mission_finished = True
                self.get_logger().info(
                    f"Misja zakończona przez {self.MODEL_DRIVER} (stop_robot). Wstrzymuję dalszą analizę."
                )

            self.history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_feedback,
            })

            for extra_tc in tool_calls[1:]:
                self.history.append({
                    "role": "tool",
                    "tool_call_id": extra_tc.id,
                    "content": "Ignored: only one tool call is executed per turn.",
                })

            return cmd_payload

        raw_text = (message.content or "").strip()
        print(f"[{self.MODEL_DRIVER}] BRAK TOOL CALL! Tekst: '{raw_text}'")
        print("-" * 50)
        self.get_logger().warning(f"{self.MODEL_DRIVER} nie wywołał żadnego narzędzia – zatrzymuję robota.")
        return {"action": "stop"}

    def _handle_discrete_response(self, message):
        raw_output = (message.content or "").strip().upper()
        print("\n" + "-" * 50)
        print(f"[{self.MODEL_DRIVER}] RAW OUTPUT: '{raw_output}'")
        print("-" * 50)

        cmd_payload, decision = build_lfm_command(raw_output)
        self.get_logger().info(f"[DISCRETE] Decyzja: {decision} -> {cmd_payload}")
        return cmd_payload


def main(args=None):
    rclpy.init(args=args)
    node = AIBrainDescNode()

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
