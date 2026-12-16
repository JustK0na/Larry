#!/usr/bin/env python3
import json
from typing import Any, Literal, Dict, Tuple
from pydantic import BaseModel, Field, ValidationError, field_validator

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
            "Positive moves forward, negative reverses, 0.0 rotates in place. "
            "Linear speed guide (absolute value): 0.5 = slowest/precise adjustment, "
            "1.5 = slow/cautious, 3.0 = normal cruising speed, 5.0 = fastest/max speed."
        ),
    )
    angular_z: float = Field(
        ...,
        ge=-MAX_ANGULAR_SPEED,
        le=MAX_ANGULAR_SPEED,
        description=(
            f"Angular velocity in rad/s (range -{MAX_ANGULAR_SPEED} to {MAX_ANGULAR_SPEED}). "
            "Positive turns left, negative turns right, 0.0 drives straight. "
            "Turn strength guide (absolute value): 0.1 = light turn, 0.3 = normal turn, "
            "0.5 = sharp turn, above 0.5 = very sharp turn."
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


class ScanLidarArgs(BaseModel):
    """Zero-argument schema for the 360-degree LiDAR scan tool."""
    pass


# Definicja narzędzi przekazywana bezpośrednio do OpenAI / LLM (tools=ROBOT_TOOLS)
ROBOT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "move_robot",
            "description": (
                "Move the mobile robot with custom linear and angular velocities for a chosen duration. "
                "Combine linear_x and angular_z to drive smoothly in a curve around obstacles. "
                "LINEAR SPEED (linear_x, m/s): positive = forward, negative = reverse, 0.0 = rotate in place; "
                "magnitude guide: 0.5 = slowest/precise, 1.5 = slow, 3.0 = normal cruising, 5.0 = fastest. "
                "ANGULAR TURN (angular_z, rad/s): positive = left, negative = right, 0.0 = straight; "
                "magnitude guide: 0.1 = light turn, 0.3 = normal turn, 0.5 = sharp turn, >0.5 = very sharp turn. "
                "DURATION (duration, seconds): float between 0.5 and 3.0."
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
    {
        "type": "function",
        "function": {
            "name": "scan_lidar",
            "description": (
                "Read the robot's 360-degree 2D LiDAR sensor without moving the robot. "
                "Returns a list of nearby physical objects (vehicles, buildings, trees, poles, etc.) "
                "with their metric distance in meters, angle_to in radians (+rad = LEFT, -rad = RIGHT, 0 = STRAIGHT), "
                "and estimated width_of_object in meters."
            ),
            "parameters": ScanLidarArgs.model_json_schema(),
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
    "You are a stateless, detailed visual scene describer for an outdoor camera mounted on a mobile robot. "
    "Examine ONLY the single current forward-facing camera frame and describe what is visually present in detail.\n"
    "Organize spatial observations using 5 horizontal directions "
    "(Left, Left-Center, Center, Right-Center, Right) and 3 distance levels (close, medium, far). "
    "You may omit any direction that has nothing notable.\n"
    "Remember: the camera cannot see the robot's own body, so any surface or plain color filling the frame "
    "belongs to a foreign object right in front of the camera.\n"
    'Return ONLY a JSON object with exactly 2 string keys: "goal_observation" and "scene_description".'
)


def _coerce_description_value(v: Any) -> str:
    """Normalizes string, dict, or list-of-dicts JSON values into clean readable text."""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, dict):
        lines = []
        for k, val in v.items():
            sub = _coerce_description_value(val)
            if sub:
                lines.append(f"{k}: {sub}")
        return "\n".join(lines)
    if isinstance(v, list):
        lines = []
        for item in v:
            if isinstance(item, dict):
                direction = item.get("direction") or item.get("sector") or item.get("zone")
                distance = item.get("distance")
                rest = {k: val for k, val in item.items() if k not in ("direction", "sector", "zone", "distance")}
                body = (
                    str(next(iter(rest.values())))
                    if len(rest) == 1
                    else ", ".join(f"{k}: {_coerce_description_value(val)}" for k, val in rest.items())
                )
                prefix = f"{direction} ({distance})" if direction and distance else (str(direction) if direction else "")
                lines.append(f"{prefix}: {body}" if prefix else body)
            else:
                lines.append(str(item))
        return "\n".join(lines)
    return str(v)


class SceneDescription(BaseModel):
    goal_observation: str = Field(
        ...,
        min_length=5,
        description=(
            "Detailed visual observation strictly about the robot's goal: whether anything related to the goal "
            "is visible, which of the 5 directions (Left, Left-Center, Center, Right-Center, Right) it appears in, "
            "its distance (close, medium, far), and its visual appearance and surrounding context."
        ),
    )
    scene_description: str = Field(
        ...,
        min_length=10,
        description=(
            "Detailed objective description of the camera frame across the 5 horizontal directions "
            "(Left, Left-Center, Center, Right-Center, Right) with distances (close, medium, far). "
            "Include colors, object/vehicle/building types, markings, walls, curbs, sidewalks, trees, and structures. "
            "Omit directions that contain nothing notable."
        ),
    )

    @field_validator("goal_observation", "scene_description", mode="before")
    @classmethod
    def _normalize_to_text(cls, v: Any) -> str:
        return _coerce_description_value(v)


def format_scene_description(desc: SceneDescription) -> str:
    return (
        f"[GOAL OBSERVATION]\n{desc.goal_observation}\n\n"
        f"[SCENE DESCRIPTION]\n{desc.scene_description}"
    )
