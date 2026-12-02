#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
from ollama import Client
import json
import threading
import time

from robot_tools import (
    ROBOT_TOOLS,
    ValidatorAssessment,
    VALIDATOR_SYSTEM_PROMPT,
    validate_tool_call,
    build_lfm_command,
)


class AIBrainNode(Node):
    def __init__(self):
        super().__init__('ai_brain_node')

        self.IP_SERVER = "192.168.100.18"
        self.remote_client = Client(host=f"http://{self.IP_SERVER}:11434")
        self.MODEL_BRAIN = 'SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M'

        self.MODEL_LFM = 'lfm3-vl:2b'
        self.MODEL_QWEN = 'qwen3-vl:8b'

        self.NUM_CTX = 16384
        self.TOKEN_THRESHOLD = int(self.NUM_CTX * 0.85)
        self.ENABLE_THINKING = False

        print("\n=== LARRY EJAJ  ===")
        user_goal = input("1. Podaj cel robota: ")
        print(
            "\nDostępne modele wizyjne:\n"
            f"  1 - {self.MODEL_LFM} (LFM decyzyjny)\n"
            f"  2 - {self.MODEL_QWEN} (Qwen - narzędzia JSON + walidator)\n"
            f"  3 - {self.MODEL_LFM} (LFM ogólny - narzędzia JSON + walidator)"
        )

        model_choice = ""
        while model_choice not in ("1", "2", "3"):
            model_choice = input("2. Wybierz opcję (1, 2 lub 3): ").strip()

        if model_choice == "2":
            self.MODEL_VISION = self.MODEL_QWEN
            self.use_tools = True
        elif model_choice == "3":
            self.MODEL_VISION = self.MODEL_LFM
            self.use_tools = True
        else:
            self.MODEL_VISION = self.MODEL_LFM
            self.use_tools = False

        # Sprawdzenie capabilities modelu na serwerze Ollama
        try:
            model_info = self.remote_client.show(self.MODEL_VISION)
            caps = getattr(model_info, 'capabilities', None) or []
        except Exception:
            caps = []

        self.supports_thinking = 'thinking' in caps
        self.supports_tools = 'tools' in caps

        if self.use_tools and not self.supports_tools:
            self.get_logger().warning(
                f"Uwaga: model {self.MODEL_VISION} nie zgłasza 'tools' w capabilities ({caps})!"
            )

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
            f"Mózg gotowy [{self.MODEL_VISION} | {mode_name}], limit pamięci: {self.NUM_CTX} tokenów. "
            "Czekam na sygnał gotowości od sterownika..."
        )

    def setup_brain(self, polish_goal):
        print("\nBielik tłumaczy...")
        brain_response = self.remote_client.chat(
            model=self.MODEL_BRAIN,
            messages=[
                {
                    'role': 'system',
                    'content': (
                        'Przetłumacz polecenie na język angielski, jeśli to możliwe bez straty informacji uprość. '
                        'Pozbądź się zbędnych znaków, emocji czy emotek zawartych w poleceniu. '
                        'Zwróć tylko JSON z kluczem "vision_prompt".'
                    )
                },
                {'role': 'user', 'content': polish_goal}
            ],
            format='json',
            keep_alive=0
        )
        brain_data = json.loads(brain_response.message.content)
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
        print(f"[BIELIK] CZYSTY CEL DLA WALIDATORA: '{self.raw_goal}'")
        print(f"[BIELIK] PROMPT DLA MODELU:        '{final_prompt}'")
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
                    daemon=True
                )
                thread.start()
            else:
                self.get_logger().warning("Robot zatrzymany, ale brak ramki wideo!")

    def assess_current_frame(self, img_bytes: bytes):
        """Bezstanowa ocena bieżącej klatki (3 stany) na tej samej instancji modelu."""
        try:
            validator_kwargs = {
                "model": self.MODEL_VISION,
                "messages": [
                    {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Exact goal to evaluate: {self.raw_goal}",
                        "images": [img_bytes],
                    },
                ],
                "format": ValidatorAssessment.model_json_schema(),
                "options": {
                    "temperature": 0.1,
                    "num_predict": 3272,
                    "num_ctx": self.NUM_CTX,
                    "num_gpu": 99,
                },
            }
            if self.supports_thinking:
                validator_kwargs["think"] = False

            response = self.remote_client.chat(**validator_kwargs)
            assessment = ValidatorAssessment.model_validate_json(response.message.content.strip())
            self.get_logger().info(f"[WALIDATOR] status={assessment.status} | {assessment.reason}")
            return assessment
        except Exception as e:
            self.get_logger().warning(f"[WALIDATOR] Błąd oceny klatki (pomijam): {e}")
            return None

    def cleanup_history(self, total_tokens):
        images_count = sum(1 for msg in self.history if isinstance(msg, dict) and 'images' in msg)
        self.get_logger().info(
            f"[Pamięć] Zużyto {total_tokens}/{self.NUM_CTX} tokenów (obrazy w historii: {images_count})"
        )

        if total_tokens <= self.TOKEN_THRESHOLD:
            return

        # 1. Usuwamy paczkę 4 najstarszych obrazów naraz, żeby nie niszczyć KV cache co turę
        removed_images = 0
        for msg in self.history[1:]:
            if isinstance(msg, dict) and 'images' in msg:
                del msg['images']
                removed_images += 1
                if removed_images >= 4:
                    break

        if removed_images > 0:
            self.get_logger().warning(
                f"[Pamięć] Przekroczono próg {self.TOKEN_THRESHOLD} tokenów ({total_tokens}). "
                f"Usunięto {removed_images} najstarszych obrazów z historii."
            )
            return

        # 2. Jeśli nie ma już obrazów, usuwamy całą najstarszą turę (user + assistant + ewentualne tool)
        if len(self.history) > 4:
            end_idx = 2
            while end_idx < len(self.history) and self.history[end_idx].get('role') != 'user':
                end_idx += 1

            if end_idx < len(self.history):
                del self.history[1:end_idx]
                self.get_logger().warning(
                    f"[Pamięć] Brak obrazów do usunięcia przy {total_tokens} tokenach. "
                    f"Usunięto najstarszą turę ({end_idx - 1} wpisów) z historii."
                )

    def process_and_execute(self, frame):
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            self.is_thinking = False
            return

        img_bytes = buffer.tobytes()

        # 1. Najpierw klatka trafia do bezstanowego walidatora (w trybie narzędziowym: Qwen i LFM ogólny)
        prompt_for_turn = self.strict_vision_prompt
        if self.use_tools:
            assessment = self.assess_current_frame(img_bytes)
            if assessment is not None:
                prompt_for_turn = (
                    f"{self.strict_vision_prompt}\n"
                    f"Validator assessment of current frame: "
                    f"status='{assessment.status}' - {assessment.reason}"
                )

        history_len_before = len(self.history)
        user_message = {
            'role': 'user',
            'content': prompt_for_turn,
            'images': [img_bytes]
        }
        self.history.append(user_message)

        try:
            chat_kwargs = {
                "model": self.MODEL_VISION,
                "messages": self.history,
                "options": {
                    "temperature": 0.35,
                    "repeat_penalty": 1.1,
                    "num_predict": 3272,
                    "num_ctx": self.NUM_CTX,
                    "num_gpu": 99
                }
            }

            if self.use_tools:
                chat_kwargs["tools"] = ROBOT_TOOLS
                if self.supports_thinking:
                    chat_kwargs["think"] = self.ENABLE_THINKING

            # 2. Następnie klatka + podstawowy prompt + odpowiedź walidatora trafiają do głównego modelu
            vision_response = self.remote_client.chat(**chat_kwargs)

            prompt_tokens = getattr(vision_response, 'prompt_eval_count', 0) or 0
            eval_tokens = getattr(vision_response, 'eval_count', 0) or 0
            total_tokens = prompt_tokens + eval_tokens

            assistant_msg = vision_response.message.model_dump(exclude_none=True)
            self.history.append(assistant_msg)

            if self.use_tools:
                cmd_payload = self._handle_tool_response(vision_response.message)
            else:
                cmd_payload = self._handle_discrete_response(vision_response.message)

            self.cleanup_history(total_tokens)

            msg = String()
            msg.data = json.dumps(cmd_payload)
            self.publisher_.publish(msg)

        except Exception as e:
            del self.history[history_len_before:]
            self.get_logger().error(f"Ollama error: {e}")

        finally:
            self.is_thinking = False

    def _handle_tool_response(self, message):
        tool_calls = getattr(message, 'tool_calls', None)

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
                'role': 'tool',
                'tool_name': func_name,
                'content': tool_feedback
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
