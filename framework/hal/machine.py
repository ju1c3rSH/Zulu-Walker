from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

import yaml

from framework.hal.camera_hub import CameraHub
from framework.hal.interface import AIInference, Battery, Display, Uart

if TYPE_CHECKING:
    from framework.ai.manager import ModelManager
try:
    from utils.boot_timing import BootTimer
except ImportError:
    BootTimer = None

logger = logging.getLogger(__name__)

_VALID_ROLES = ("all", "control", "vision")
_VALID_RUNTIME_MODES = ("thread", "process", "auto")


@dataclass(frozen=True, slots=True)
class ProcessConfig:
    heartbeat_timeout_s: float = 3.0
    startup_timeout_s: float = 15.0
    control_affinity: tuple[int, ...] = (0,)
    vision_affinity: tuple[int, ...] = (1,)


def platform_supports_process(platform: str) -> bool:
    target = f"framework.hal.platforms.{platform}"
    try:
        mod = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name == target:
            return True
        raise
    return bool(getattr(mod, "SUPPORTS_PROCESS", True))


def resolve_runtime_mode(cfg: Optional[dict]) -> str:
    cfg = cfg or {}
    raw = cfg.get("runtime_mode")
    mode = "thread" if raw is None else raw
    if not isinstance(mode, str) or mode not in _VALID_RUNTIME_MODES:
        raise ValueError(
            f"Invalid runtime_mode={raw!r}; expected one of {_VALID_RUNTIME_MODES}"
        )
    platform = str(cfg.get("platform", "maixcam2"))
    supports_proc = platform_supports_process(platform)
    if mode == "auto":
        return "process" if supports_proc else "thread"
    if mode == "process" and not supports_proc:
        raise ValueError(
            f"runtime_mode='process' is not supported on {platform} (use 'thread' or 'auto')"
        )
    return mode


def parse_process_config(cfg: Optional[dict]) -> ProcessConfig:
    """Parse and validate the optional ``process:`` section."""
    raw = (cfg or {}).get("process")
    if raw is None:
        return ProcessConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid process config: expected mapping, got {type(raw).__name__}")
    hb = float(raw.get("heartbeat_timeout_s", 3.0))
    startup = float(raw.get("startup_timeout_s", 15.0))
    if hb <= 0.0:
        raise ValueError(f"process.heartbeat_timeout_s must be > 0, got {hb}")
    if startup <= 0.0:
        raise ValueError(f"process.startup_timeout_s must be > 0, got {startup}")
    ctrl = tuple(int(c) for c in raw.get("control_affinity", (0,)))
    viz = tuple(int(c) for c in raw.get("vision_affinity", (1,)))
    return ProcessConfig(
        heartbeat_timeout_s=hb,
        startup_timeout_s=startup,
        control_affinity=ctrl,
        vision_affinity=viz,
    )


def _runtime_options(raw: Any) -> dict:
    """The accelerator block of the config, or an empty dict when absent.

    The block is read from ``ai.runtime`` and from ``ai.models[].runtime``.
    It is passed to the engine verbatim: the engine layer owns the
    vocabulary (providers, device, fallback), so the configuration loader
    stays a loader and does not grow a second copy of the schema.
    """
    if isinstance(raw, dict):
        return dict(raw)
    if raw is not None:
        logger.warning("ai.runtime must be a mapping, ignoring %r", raw)
    return {}


def _init_model_manager(ai_config: dict) -> tuple["ModelManager", AIInference]:
    """Build and initialize ``ModelManager`` + ``AIInference`` bridge from ``ai:`` config."""
    from framework.ai.backends import probe_backend
    from framework.ai.compat import ModelManagerAIAdapter
    from framework.ai.config import parse_ai_config
    from framework.ai.manager import ModelManager

    cfg = parse_ai_config(ai_config)
    probe_backend(cfg.backend)

    manager = ModelManager(
        switch_timeout_ms=cfg.switch_timeout_ms,
        default_backend=cfg.backend,
    )
    adapter = ModelManagerAIAdapter(manager, default_backend=cfg.backend)
    for spec in cfg.models:
        manager.register(spec)
        adapter._specs[spec.name] = spec

    manager.preload(budget_ms=cfg.preload_budget_ms)
    if cfg.active:
        manager.switch(cfg.active)
    return manager, adapter


class Machine:
    def __init__(
        self,
        camera_hub: CameraHub,
        display: Display,
        uart: Uart,
        ai: Optional[AIInference] = None,
        exit_check: Optional[object] = None,
        sys_info: Optional[object] = None,
        platform: Optional[str] = None,
        battery: Optional[Battery] = None,
        canvas_factory: Optional[object] = None,
        model_manager: Optional["ModelManager"] = None,
        owned_resources: Optional[frozenset[str]] = None,
    ) -> None:
        self.camera_hub = camera_hub
        self.display = display
        self.uart = uart
        self.ai = ai
        self.model_manager = model_manager
        self.platform = platform
        self.exit_check = exit_check
        self.sys_info = sys_info
        self.canvas_factory = canvas_factory
        self.battery = battery
        self._owned_resources = owned_resources

    @classmethod
    def _role_resources(cls, role: str, has_panel: bool) -> tuple[str, ...]:
        if role == "all":
            return (
                "cameras",
                "ai",
                "canvas",
                "display",
                "uart",
                "battery",
                "sysinfo",
                "exit_check",
            )
        if role == "control":
            return ("uart", "battery", "sysinfo", "exit_check")
        if role == "vision":
            if has_panel:
                return ("cameras", "ai", "canvas")
            return ("cameras", "ai", "canvas", "display")
        raise ValueError(f"Invalid Machine role={role!r}; expected {_VALID_ROLES}")

    @classmethod
    def create(cls, config_path: str = "project_config.yaml", role: str = "all") -> "Machine":
        """Build a Machine from config using legacy ``role`` scope."""
        if role not in _VALID_ROLES:
            raise ValueError(f"Invalid Machine role={role!r}; expected {_VALID_ROLES}")

        path = Path(config_path)
        if not path.exists():
            logger.warning("%s not found, using platform=maixcam2 defaults", config_path)
            cfg: dict[str, Any] = {}
        else:
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
            resolve_runtime_mode(cfg)
            parse_process_config(cfg)

        platform = cfg.get("platform", "maixcam2")
        platform_mod = importlib.import_module(f"framework.hal.platforms.{platform}")
        has_panel = callable(getattr(platform_mod, "create_panel", None))
        resources = cls._role_resources(role, has_panel)
        return cls.create_for_domain(config_path, resources=resources, cfg=cfg)

    @classmethod
    def create_for_domain(
        cls,
        config_path: str = "project_config.yaml",
        resources: Iterable[str] = (),
        *,
        cfg: Optional[dict[str, Any]] = None,
    ) -> "Machine":
        """Build a Machine initializing only the HAL resources owned by a domain."""
        from framework.runtime.resources import validate_resource_names

        owned = set(validate_resource_names(resources, owner="domain"))

        bt = BootTimer("machine") if BootTimer else None
        if cfg is None:
            path = Path(config_path)
            if not path.exists():
                logger.warning("%s not found, using platform=maixcam2 defaults", config_path)
                cfg = {}
            else:
                with open(path) as f:
                    cfg = yaml.safe_load(f) or {}

        platform = cfg.get("platform", "maixcam2")
        display_enabled = bool(cfg.get("display_enabled", True))
        cameras_config = cfg.get("cameras", [])
        uart_defaults = cfg.get("uart_defaults", {})
        uart_config = {
            "port": uart_defaults.get("port", "/dev/ttyS1"),
            "baudrate": uart_defaults.get("baudrate", 921600),
        }
        ai_config = cfg.get("ai")

        if bt:
            bt.mark("config")
        platform_mod = importlib.import_module(f"framework.hal.platforms.{platform}")

        hub = CameraHub.init_instance(platform)

        exit_factory = (
            getattr(platform_mod, "create_exit_check", None)
            if "exit_check" in owned
            else None
        )
        exit_check = exit_factory() if callable(exit_factory) else None

        source_resolver = (
            getattr(platform_mod, "resolve_camera_source", None)
            if "cameras" in owned
            else None
        )
        canvas_factory = (
            getattr(platform_mod, "create_canvas", None)
            if "canvas" in owned
            else None
        )
        if not callable(canvas_factory):
            canvas_factory = None

        sysinfo_factory = (
            getattr(platform_mod, "create_sys_info", None)
            if "sysinfo" in owned
            else None
        )
        try:
            sys_info = sysinfo_factory() if callable(sysinfo_factory) else None
        except Exception as e:
            logger.warning("SysInfo unavailable: %s", e)
            sys_info = None

        if "cameras" in owned:
            for cam_cfg in cameras_config:
                cid = cam_cfg.get("camera_id", str(cam_cfg.get("source", "")))
                raw_source = cam_cfg["source"]
                if callable(source_resolver):
                    source = source_resolver(raw_source)
                    if source != raw_source:
                        logger.info("Camera '%s': source %s -> %s", cid, raw_source, source)
                else:
                    source = raw_source
                hub.open(
                    camera_id=cid,
                    source=source,
                    width=cam_cfg.get("width", 640),
                    height=cam_cfg.get("height", 480),
                    fps=cam_cfg.get("fps"),
                    camera_stream_queue_size=cam_cfg.get("camera_stream_queue_size", 2),
                    focal_length_mm=cam_cfg.get("focal_length_mm"),
                    sensor_width_mm=cam_cfg.get("sensor_width_mm"),
                    sensor_height_mm=cam_cfg.get("sensor_height_mm"),
                    exposure_us=cam_cfg.get("exposure_us"),
                    gain=cam_cfg.get("gain"),
                    aec=cam_cfg.get("aec"),
                )
        if bt:
            bt.mark("cameras")

        display = (
            platform_mod.create_display()
            if ("display" in owned and display_enabled)
            else None
        )
        if "display" in owned and display_enabled and display is None:
            logger.info("Display disabled or unavailable")

        uart = None
        if "uart" in owned:
            try:
                uart = platform_mod.create_uart(**uart_config)
            except Exception as e:
                logger.warning("UART creation failed (non-fatal): %s", e)
                uart = None

        battery: Optional[Battery] = None
        battery_factory = (
            getattr(platform_mod, "create_battery", None)
            if "battery" in owned
            else None
        )
        if callable(battery_factory):
            try:
                battery = battery_factory()
            except Exception as e:
                logger.warning("Battery creation failed (non-fatal): %s", e)
                battery = None

        ai: Optional[AIInference] = None
        model_manager: Optional["ModelManager"] = None
        if "ai" in owned and ai_config is not None:
            backend_id = str(ai_config.get("backend") or "").strip()
            engine_id = str(ai_config.get("engine") or "").strip()
            if backend_id:
                model_manager, ai = _init_model_manager(ai_config)
            else:
                runtime_options = _runtime_options(ai_config.get("runtime"))
                try:
                    if engine_id:
                        ai = platform_mod.create_ai(
                            engine=engine_id,
                            switch_timeout_ms=int(
                                ai_config.get("switch_timeout_ms", 2000)
                            ),
                            frame=ai_config.get("frame"),
                            runtime_options=runtime_options,
                        )
                    else:
                        ai = platform_mod.create_ai()
                    models_cfg = ai_config.get("models", [])
                    for m in models_cfg:
                        manifest_path = m.get("manifest")
                        model_runtime = _runtime_options(m.get("runtime"))
                        if manifest_path:
                            ai.add(
                                nick_name=m["nick_name"],
                                model_path=m["model"],
                                model_type=m.get("model_type", "auto"),
                                manifest_path=manifest_path,
                                runtime_options=model_runtime,
                            )
                        else:
                            ai.add(
                                nick_name=m["nick_name"],
                                model_path=m["model"],
                                model_type=m.get("model_type", "auto"),
                            )
                    active = ai_config.get("active")
                    if active:
                        if active in ai.models:
                            ai.switch(active)
                        else:
                            logger.warning(
                                "AI active model '%s' not in registered models %s",
                                active,
                                ai.models,
                            )
                except Exception as e:
                    logger.error("Failed to initialize AI: %s", e)
                    if engine_id:
                        raise
                    ai = None
        if bt:
            bt.summary("TOTAL")

        return cls(
            camera_hub=hub,
            display=display,
            uart=uart,
            ai=ai,
            exit_check=exit_check,
            sys_info=sys_info,
            platform=platform,
            battery=battery,
            canvas_factory=canvas_factory,
            model_manager=model_manager,
            owned_resources=frozenset(owned),
        )

    def close(self) -> None:
        if self.camera_hub and (
            self._owned_resources is None or "cameras" in self._owned_resources
        ):
            try:
                self.camera_hub.release_all()
            except Exception as e:
                logger.error("CameraHub release_all error: %s", e)
        if self.display:
            try:
                self.display.close()
            except Exception as e:
                logger.error("Display close error: %s", e)
        if self.uart:
            try:
                self.uart.disconnect()
            except Exception as e:
                logger.error("UART disconnect error: %s", e)
        if self.model_manager is not None:
            try:
                self.model_manager.close()
            except Exception as e:
                logger.error("ModelManager close error: %s", e)
        elif self.ai is not None:
            try:
                self.ai.unload()
            except Exception as e:
                logger.error("AI unload error: %s", e)
