#!/usr/bin/env python3
import json
from typing import Any, Literal, Dict, Tuple
from pydantic import BaseModel, Field, ValidationError

# Wspólne limity bezpieczeństwa (spójne ze sterownikiem robot_driver.py)
MAX_LINEAR_SPEED = 5
MAX_ANGULAR_SPEED = 5.0
MIN_DURATION = 0.5
MAX_DURATION = 3.0


class MoveRobotArgs(BaseModel):
    reason: str = Field(
        ...,
        min_length=3,
        description="Short explanation of what you have seen in last frames what do you  see in the image and what parameter will you choose and why.",
    )
    linear_x: float = Field(
        ...,
        ge=-MAX_LINEAR_SPEED,
        le=MAX_LINEAR_SPEED,
        description=(
            f"Forward/backward velocity in m/s (range -{MAX_LINEAR_SPEED} to {MAX_LINEAR_SPEED}). "
            "Positive moves forward, negative reverses, 0.0 rotates in place."
        ),
    )
    angular_z: float = Field(
        ...,
        ge=-MAX_ANGULAR_SPEED,
        le=MAX_ANGULAR_SPEED,
        description=(
            f"Angular velocity in rad/s (range -{MAX_ANGULAR_SPEED} to {MAX_ANGULAR_SPEED}). "
            "Positive turns left, negative turns right, 0.0 drives straight."
        ),
    )
    duration: float = Field(
        ...,
        ge=MIN_DURATION,
        le=MAX_DURATION,
        description=f"Movement duration in seconds (range {MIN_DURATION} to {MAX_DURATION}).",
    )



class StopRobotArgs(BaseModel):
    reason: str = Field(
        ...,
        min_length=3,
        description="target goal reached right in front of the robot.",
    )


# Definicja narzędzi przekazywana bezpośrednio do ollama.Client.chat(..., tools=ROBOT_TOOLS)
ROBOT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move_robot",
            "description": (
                "Move the mobile robot with custom linear and angular velocities for a chosen duration. "
                "Combine linear_x and angular_z to drive smoothly in a curve around obstacles. "
                "angular_z below 0 means turning right and positive value means turning left. "
                "linear_x below 0 means backing up and positive value means going forward. "
                "use values below 0.5 ONLY for for small precise adjustements, normally use larger values. "
                "u can use any float values between 0.0 and 5.0 for speed and any float value between 0.5 and 3.0 fo duration"
            ),
            "parameters": MoveRobotArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stop_robot",
            "description": (
                "FINAL ACTION: Terminate the mission. Call this ONLY when you clearly see the target goal "
                "right in front of the robot and have reached it. "
                "NEVER call stop_robot just because the target is not visible yet. keep searching by rotating and driving."
            ),
            "parameters": StopRobotArgs.model_json_schema(),
        },
    },
]


def validate_tool_call(func_name: str, raw_args: Any) -> Tuple[Dict[str, Any], str, str]:
    """
    Waliduje wywołanie narzędzia z LLM-a przez Pydantic.
    Zwraca krotkę: (cmd_payload_dla_ROS, feedback_dla_LLM, komunikat_do_logu).
    """
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            return (
                {"action": "stop"},
                f"Error: invalid JSON arguments ({e}). Robot stopped for safety.",
                f"[BŁĄD JSON] {e}",
            )

    if not isinstance(raw_args, dict):
        return (
            {"action": "stop"},
            "Error: tool arguments must be a JSON object. Robot stopped.",
            f"[BŁĄD TYPU] Otrzymano {type(raw_args).__name__}",
        )

    try:
        if func_name == "move_robot":
            args = MoveRobotArgs(**raw_args)
            payload = {
                "action": "move",
                "linear_x": round(args.linear_x, 3),
                "angular_z": round(args.angular_z, 3),
                "duration": round(args.duration, 2),
            }
            feedback = (
                f"Executed move_robot: linear_x={payload['linear_x']} m/s, "
                f"angular_z={payload['angular_z']} rad/s, duration={payload['duration']}s."
            )
            log_msg = f"[QWEN MOVE] {args.reason} | {payload}"
            return payload, feedback, log_msg

        if func_name == "stop_robot":
            args = StopRobotArgs(**raw_args)
            payload = {"action": "stop"}
            feedback = "Executed stop_robot: robot is stopped."
            log_msg = f"[QWEN STOP] {args.reason}"
            return payload, feedback, log_msg

        return (
            {"action": "stop"},
            f"Error: unknown tool '{func_name}'. Available tools: move_robot, stop_robot.",
            f"[NIEZNANE NARZĘDZIE] {func_name}",
        )

    except ValidationError as ve:
        short_err = "; ".join(
            f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
            for err in ve.errors()
        )
        return (
            {"action": "stop"},
            f"Validation error ({short_err}). Adjust values to allowed ranges. Robot stopped.",
            f"[WALIDACJA ODRZUCONA] {short_err} | surowe argumenty: {raw_args}",
        )


def build_lfm_command(raw_output: str) -> Tuple[Dict[str, Any], str]:
    """
    Mapuje klasyczną odpowiedź jednosłowną z LFM (DRIVE/LEFT/RIGHT/STOP)
    na ten sam format JSON, którego używa robot_driver.py.
    """
    lfm_map = {
        "DRIVE": {"action": "move", "linear_x": 0.3, "angular_z": 0.0, "duration": 1.5},
        "LEFT":  {"action": "move", "linear_x": 0.0, "angular_z": 0.5, "duration": 1.5},
        "RIGHT": {"action": "move", "linear_x": 0.0, "angular_z": -0.5, "duration": 1.5},
        "STOP":  {"action": "stop"},
    }

    words = raw_output.strip().upper().split()
    decision = "STOP"
    if words:
        for move in ("DRIVE", "STOP", "LEFT", "RIGHT"):
            if move in words[0]:
                decision = move
                break

    return lfm_map[decision], decision


VALIDATOR_SYSTEM_PROMPT = (
    "You are a stateless visual goal validator for a mobile robot. "
    "Evaluate ONLY the single current camera image against the exact goal.\n"
    "Choose strictly one of 3 statuses:\n"
    "1. 'goal_achieved': The exact goal is ALREADY completed right now in this frame "
    "(for example, if the goal is 'park next to the tree', the robot must already be right next to the tree—"
    "merely seeing the tree in the distance is NOT enough!).\n"
    "2. 'blocked_must_reverse': The view is blocked up close by a wall, vehicle, or obstacle, "
    "meaning the robot is stuck and must reverse.\n"
    "remember that plain color as an image is evidence that robot is too close to something and therefore stuck"
    "robot cannot see it's body so any elemnts in the image are allways from foreign objects\n"
    "3. 'not_achieved_yet': The goal is not completed yet (target is not visible, or target is visible far away "
    "and the robot still needs to drive closer or maneuver)."
)


class ValidatorAssessment(BaseModel):
    reason: str = Field(
        ...,
        min_length=5,
        description="very short, max 1-sentence justification based strictly on what is visible in the current image.",
    )
    status: Literal["goal_achieved", "not_achieved_yet", "blocked_must_reverse"] = Field(
        ...,
        description="Current mission status based strictly on this single image and the exact goal.",
    )


DESCRIBER_SYSTEM_PROMPT = (
    "You are a stateless visual scene describer for a mobile robot navigating outdoors. "
    "Evaluate ONLY the single current forward-facing camera image so a text-only planner can steer without seeing it.\n"
    "Use relative distances (very close, close, medium, far) and horizontal positions (left, center, right).\n"
    "Remember: the robot cannot see its own body, so any surface or plain color filling the view is a foreign obstacle up close.\n"
    'Return ONLY a JSON object with exactly 3 keys ("target_info", "surroundings", "drivable_path"), '
    "keeping each value to 1 short factual sentence:\n"
    '- "target_info": whether the exact goal target is visible, its bearing (left/center/right), and relative distance.\n'
    '- "surroundings": key vehicles (with colors), buildings, road markings, sidewalks, and trees on LEFT, CENTER, and RIGHT.\n'
    '- "drivable_path": clearest open direction to drive/turn and any immediate obstacle very close ahead.'
)


class SceneDescription(BaseModel):
    target_info: str = Field(
        ...,
        min_length=5,
        description="1 short sentence: is the exact goal target visible? State bearing (left/center/right) and relative distance (very close/close/medium/far).",
    )
    surroundings: str = Field(
        ...,
        min_length=5,
        description="1 short sentence: key objects, vehicles (with colors), buildings, road markings, and trees on LEFT, CENTER, and RIGHT with relative distances.",
    )
    drivable_path: str = Field(
        ...,
        min_length=5,
        description="1 short sentence: clearest open direction to drive/turn and any immediate obstacle very close ahead.",
    )


def format_scene_description(desc: SceneDescription) -> str:
    return (
        f"Target: {desc.target_info}\n"
        f"Surroundings (L/C/R): {desc.surroundings}\n"
        f"Drivable path & hazards: {desc.drivable_path}"
    )
