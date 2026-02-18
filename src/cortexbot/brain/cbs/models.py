"""CBS Flow models -- Pydantic models voor stateful multi-turn flows."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any


@dataclass
class FlowCondition:
    """Een enkele conditie voor trigger of transitie."""

    type: str  # tool_called, message_pattern, response_contains, variable_set, etc.
    # Type-specifieke velden
    tool: str = ""
    pattern: str = ""
    field: str = ""
    operator: str = ""  # exists, equals, gt, lt
    value: Any = None
    question: str = ""  # voor llm_eval
    # Composite
    conditions: list[FlowCondition] = dc_field(default_factory=list)
    logic: str = "and"  # and/or voor composite
    # Fallback
    max_repeats: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowCondition:
        sub_conditions = [
            cls.from_dict(c) for c in data.get("conditions", [])
        ]
        return cls(
            type=data.get("type", ""),
            tool=data.get("tool", ""),
            pattern=data.get("pattern", ""),
            field=data.get("field", ""),
            operator=data.get("operator", ""),
            value=data.get("value"),
            question=data.get("question", ""),
            conditions=sub_conditions,
            logic=data.get("logic", "and"),
            max_repeats=data.get("max_repeats", 0),
        )


@dataclass
class FlowAction:
    """Een actie die uitgevoerd wordt bij een transitie."""

    type: str  # emit_event, set_variable, trigger_flow, cancel_flow, store_memory
    # Type-specifieke velden
    event: str = ""
    variable: str = ""
    value: Any = None
    flow_id: str = ""
    content: str = ""
    layer: str = "short_term"
    importance: float = 0.5

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowAction:
        return cls(
            type=data.get("type", ""),
            event=data.get("event", ""),
            variable=data.get("variable", ""),
            value=data.get("value"),
            flow_id=data.get("flow_id", ""),
            content=data.get("content", ""),
            layer=data.get("layer", "short_term"),
            importance=data.get("importance", 0.5),
        )


@dataclass
class FlowTransition:
    """Een mogelijke overgang tussen stappen."""

    when: FlowCondition
    goto: str  # step id
    set: dict[str, str] = dc_field(default_factory=dict)  # variabelen zetten (supports {extract:...})
    actions: list[FlowAction] = dc_field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowTransition:
        when_data = data.get("when", {})
        actions_data = data.get("actions", [])
        return cls(
            when=FlowCondition.from_dict(when_data),
            goto=data.get("goto", ""),
            set=data.get("set", {}),
            actions=[FlowAction.from_dict(a) for a in actions_data],
        )


@dataclass
class FlowStep:
    """Een stap in een flow met prompt injection en transities."""

    id: str
    prompt_injection: str = ""
    transitions: list[FlowTransition] = dc_field(default_factory=list)
    terminal: bool = False
    actions: list[FlowAction] = dc_field(default_factory=list)  # entry actions

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowStep:
        transitions = [
            FlowTransition.from_dict(t) for t in data.get("transitions", [])
        ]
        actions = [
            FlowAction.from_dict(a) for a in data.get("actions", [])
        ]
        return cls(
            id=data.get("id", ""),
            prompt_injection=data.get("prompt_injection", ""),
            transitions=transitions,
            terminal=data.get("terminal", False),
            actions=actions,
        )


@dataclass
class FlowVariable:
    """Een variabele-definitie in een flow."""

    name: str
    type: str = "string"
    default: Any = ""

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> FlowVariable:
        return cls(
            name=name,
            type=data.get("type", "string"),
            default=data.get("default", ""),
        )


@dataclass
class FlowTrigger:
    """Trigger-configuratie voor een flow."""

    conditions: list[FlowCondition] = dc_field(default_factory=list)
    singleton: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowTrigger:
        conditions = [
            FlowCondition.from_dict(c) for c in data.get("conditions", [])
        ]
        return cls(
            conditions=conditions,
            singleton=data.get("singleton", False),
        )


@dataclass
class FlowSettings:
    """Instellingen voor een flow."""

    priority: int = 10
    min_trust_level: str = "owner"
    timeout_minutes: int = 30
    max_steps: int = 20
    persist: bool = True
    permanent: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowSettings:
        return cls(
            priority=data.get("priority", 10),
            min_trust_level=data.get("min_trust_level", "owner"),
            timeout_minutes=data.get("timeout_minutes", 30),
            max_steps=data.get("max_steps", 20),
            persist=data.get("persist", True),
            permanent=data.get("permanent", False),
        )


@dataclass
class Flow:
    """Volledige flow-definitie, geladen uit YAML."""

    id: str
    name: str
    description: str = ""
    trigger: FlowTrigger = dc_field(default_factory=FlowTrigger)
    settings: FlowSettings = dc_field(default_factory=FlowSettings)
    variables: dict[str, FlowVariable] = dc_field(default_factory=dict)
    steps: list[FlowStep] = dc_field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Flow:
        variables = {}
        for name, var_data in data.get("variables", {}).items():
            if isinstance(var_data, dict):
                variables[name] = FlowVariable.from_dict(name, var_data)
            else:
                variables[name] = FlowVariable(name=name, default=var_data)

        steps = [FlowStep.from_dict(s) for s in data.get("steps", [])]
        trigger_data = data.get("trigger", {})
        settings_data = data.get("settings", {})

        return cls(
            id=data.get("id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            trigger=FlowTrigger.from_dict(trigger_data),
            settings=FlowSettings.from_dict(settings_data),
            variables=variables,
            steps=steps,
        )

    def get_step(self, step_id: str) -> FlowStep | None:
        for step in self.steps:
            if step.id == step_id:
                return step
        return None
