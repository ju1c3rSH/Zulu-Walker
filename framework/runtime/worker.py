from __future__ import annotations

from contextlib import ExitStack
import logging
import os
import threading
import time
import traceback
from typing import Any, Callable, Optional

from framework.cmd_queue import CmdQueue
from framework.hal.machine import Machine
from framework.ipc.pipe_channels import MultiPipeCmdReceiver, PipeCmdReceiver, PipeEventEmitter
from framework.ipc.shm_slot import ShmDoubleBufferSlot, ShmSeqLockSlot
from framework.runtime.channels import (
    ChannelRegistry,
    InProcessCmdChannel,
    InProcessEventBridge,
    InProcessFrameChannel,
    InProcessSlotChannel,
    ShmSlotChannel,
    build_channel_registry,
)
from framework.runtime.descriptor import DomainContext, ModuleDescriptor
from framework.runtime.runner import DomainRunner
from framework.runtime.spec import DomainSpec
from framework.runtime.topology import TopologyPlan
from utils.cpu_affinity import bind_cores

logger = logging.getLogger(__name__)


def _apply_worker_observability(cfg: dict[str, Any]) -> None:
    from utils import log_util

    obs = cfg.get("observability")
    if isinstance(obs, dict):
        if "perf" in obs or "perf_detail" in obs:
            log_util.set_perf_gate(perf=obs.get("perf"), detail=obs.get("perf_detail"))
        if "perf_interval_s" in obs:
            log_util.set_perf_interval(obs.get("perf_interval_s"))
        return
    if "perf_log_enabled" in cfg:
        log_util.set_perf_log(bool(cfg["perf_log_enabled"]))


class _WorkerCmdEndpoint:
    def __init__(self, receiver: Any, maxlen: int = 64) -> None:
        self._receiver = receiver
        self._queue = CmdQueue(maxlen=maxlen)

    def pull(self) -> None:
        self._receiver.drain_into(self._queue)

    def drain(self):
        return self._queue.drain()

    def close(self) -> None:
        self._receiver.close()


def domain_worker_main(params: dict[str, Any]) -> None:
    from utils.log_util import set_log_forwarder

    domain_spec: DomainSpec = params["domain_spec"]
    descriptors: list[ModuleDescriptor] = params["descriptors"]
    config_path: str = params["config_path"]
    raw_config: dict[str, Any] = params["raw_config"]
    hb_shm_name: str = params["hb_shm_name"]
    channel_descriptors: list[dict[str, Any]] = params["channel_descriptors"]
    topology: TopologyPlan = params["topology"]
    ctl_recv = params["ctl_recv"]
    evt_send = params["evt_send"]
    ppid: int = int(params["ppid"])

    allow_events: list[str] = []
    unbounded_events = False
    for ch in domain_spec.channels.values():
        if ch.kind == "event_bridge":
            if ch.events:
                allow_events.extend(ch.events)
            else:
                unbounded_events = True

    emitter = PipeEventEmitter(
        evt_send,
        allowlist=None if (unbounded_events or not allow_events) else allow_events,
    )

    def _forward_log(msg: str) -> None:
        try:
            emitter.send_raw("LOG", msg)
        except (BrokenPipeError, EOFError, OSError, ValueError):
            pass

    set_log_forwarder(_forward_log)
    bind_cores(domain_spec.cores, f"domain:{domain_spec.name}")

    ctl_receiver = PipeCmdReceiver(ctl_recv)
    cmd_endpoints: list[_WorkerCmdEndpoint] = []

    with ExitStack() as stack:
        stack.callback(emitter.close)
        stack.callback(ctl_receiver.close)
        stack.callback(set_log_forwarder, None)
        try:
            _apply_worker_observability(raw_config)
            machine = Machine.create_for_domain(
                config_path,
                resources=domain_spec.resources,
                cfg=raw_config,
            )
            stack.callback(machine.close)

            hb_shm = ShmSeqLockSlot(name=hb_shm_name, codec="bytes", create=False)
            stack.callback(hb_shm.close, unlink=False)

            channels: dict[str, Any] = {}
            for info in channel_descriptors:
                cname = info["name"]
                ckind = info["kind"]
                if ckind == "slot":
                    codec_spec = info.get("codec", "json")
                    base_codec = codec_spec if codec_spec in ("json", "bytes") else "bytes"
                    shm = ShmSeqLockSlot(name=info["shm_name"], codec=base_codec, create=False)
                    ch = ShmSlotChannel(shm, codec_spec=codec_spec)
                    stack.callback(ch.close)
                    channels[cname] = ch
                elif ckind == "frame_slot":
                    fshm = ShmDoubleBufferSlot(name=info["shm_name"], create=False)
                    stack.callback(fshm.close)
                    channels[cname] = fshm
                elif ckind == "cmd_queue":
                    raw_recvs = info.get("pipe_recvs")
                    if raw_recvs is not None:
                        receiver: Any = (
                            MultiPipeCmdReceiver(raw_recvs)
                            if len(raw_recvs) > 1
                            else PipeCmdReceiver(raw_recvs[0])
                        )
                    else:
                        receiver = PipeCmdReceiver(info["pipe_recv"])
                    ep = _WorkerCmdEndpoint(
                        receiver,
                        maxlen=int(info.get("maxlen", 64)),
                    )
                    cmd_endpoints.append(ep)
                    stack.callback(ep.close)
                    channels[cname] = ep
                elif ckind == "event_bridge":
                    channels[cname] = emitter

            ctx = DomainContext(
                domain_name=domain_spec.name,
                machine=machine,
                event_bus=None,
                config=raw_config,
                runtime=dict(domain_spec.runtime),
                channels=ChannelRegistry(),
                wdt_feed=lambda: None,
            )

            runner = DomainRunner(domain_spec, descriptors)
            stack.callback(runner.stop)
            runner.setup(
                ctx,
                channel_resolver=lambda mod_name: build_channel_registry(
                    mod_name, channels, topology
                ),
            )
            runner.start()

            now_ns = time.monotonic_ns()
            hb_shm.write_heartbeat(now_ns)
            emitter.send_raw(
                "READY",
                {"domain": domain_spec.name, "modules": [d.name for d in descriptors]},
            )

            last_hb_ns = [now_ns]
            ctl_queue = CmdQueue(maxlen=16)

            def _should_stop() -> bool:
                if os.getppid() != ppid:
                    return True
                ctl_receiver.drain_into(ctl_queue)
                return ctl_receiver.eof or any(
                    kind == "SHUTDOWN" for kind, _ in ctl_receiver.control_messages
                )

            def _on_tick() -> None:
                for ep in cmd_endpoints:
                    ep.pull()

            def _on_heartbeat(any_work: bool) -> None:
                cur_ns = time.monotonic_ns()
                if any_work or (cur_ns - last_hb_ns[0]) >= 100_000_000:
                    hb_shm.write_heartbeat(cur_ns)
                    last_hb_ns[0] = cur_ns

            runner.run_loop(
                should_stop=_should_stop,
                on_tick=_on_tick,
                on_heartbeat=_on_heartbeat,
            )
        except Exception:
            try:
                emitter.send_raw("ERROR", traceback.format_exc())
            except (BrokenPipeError, EOFError, OSError, ValueError):
                pass


class DomainThreadRunner:
    def __init__(
        self,
        domain_spec: DomainSpec,
        descriptors: list[ModuleDescriptor],
        *,
        config_path: str,
        raw_config: dict[str, Any],
        channels: dict[str, Any],
        topology: TopologyPlan,
        event_bus: Any = None,
        wdt_feed: Optional[Callable[[], None]] = None,
    ) -> None:
        self.spec = domain_spec
        self._descriptors = descriptors
        self._config_path = config_path
        self._raw_config = raw_config
        self._channels = channels
        self._topology = topology
        self._event_bus = event_bus
        self._wdt_feed = wdt_feed or (lambda: None)

        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._startup_error: Optional[BaseException] = None
        self._runtime_error: Optional[str] = None
        self._last_hb_ns: int = 0
        self._thread: Optional[threading.Thread] = None

    def start(self, *, wdt_feed: Optional[Callable[[], None]] = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._startup_error = None
        self._runtime_error = None

        self._thread = threading.Thread(
            target=self._run,
            name=f"domain-{self.spec.name}",
            daemon=True,
        )
        self._thread.start()

        feed = wdt_feed or self._wdt_feed
        deadline = time.monotonic() + self.spec.startup_timeout_s
        while time.monotonic() < deadline:
            feed()
            if self._ready_event.wait(timeout=0.1):
                break
        if not self._ready_event.is_set():
            self.stop()
            raise TimeoutError(
                f"Thread domain '{self.spec.name}' did not become ready within "
                f"{self.spec.startup_timeout_s}s"
            )
        if self._startup_error is not None:
            self.stop()
            raise RuntimeError(
                f"Thread domain '{self.spec.name}' failed during startup: {self._startup_error}"
            ) from self._startup_error

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_healthy(self, now_ns: Optional[int] = None) -> bool:
        if not self.is_alive() or self._runtime_error is not None or self._last_hb_ns <= 0:
            return False
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        timeout_ns = int(self.spec.heartbeat_timeout_s * 1_000_000_000)
        return (now - self._last_hb_ns) < timeout_ns

    def pop_error(self) -> Optional[str]:
        err = self._runtime_error
        self._runtime_error = None
        return err

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def _run(self) -> None:
        bind_cores(self.spec.cores, f"domain:{self.spec.name}")
        with ExitStack() as stack:
            try:
                machine = Machine.create_for_domain(
                    self._config_path,
                    resources=self.spec.resources,
                    cfg=self._raw_config,
                )
                stack.callback(machine.close)

                ctx = DomainContext(
                    domain_name=self.spec.name,
                    machine=machine,
                    event_bus=self._event_bus,
                    config=self._raw_config,
                    runtime=dict(self.spec.runtime),
                    channels=ChannelRegistry(),
                    wdt_feed=self._wdt_feed,
                )
                runner = DomainRunner(self.spec, self._descriptors)
                stack.callback(runner.stop)
                runner.setup(
                    ctx,
                    channel_resolver=lambda mod_name: build_channel_registry(
                        mod_name, self._channels, self._topology
                    ),
                )
                runner.start()

                self._last_hb_ns = time.monotonic_ns()
                self._ready_event.set()

                runner.run_loop(
                    should_stop=self._stop_event.is_set,
                    on_heartbeat=lambda _work: setattr(self, "_last_hb_ns", time.monotonic_ns()),
                )
            except BaseException as exc:
                if not self._ready_event.is_set():
                    self._startup_error = exc
                    self._ready_event.set()
                else:
                    self._runtime_error = traceback.format_exc()


def build_in_process_channels(
    domain_spec: DomainSpec,
    *,
    event_bus: Any = None,
) -> dict[str, Any]:
    channels: dict[str, Any] = {}
    for ch_name, ch_spec in domain_spec.channels.items():
        if ch_spec.kind == "slot":
            channels[ch_name] = InProcessSlotChannel()
        elif ch_spec.kind == "frame_slot":
            channels[ch_name] = InProcessFrameChannel()
        elif ch_spec.kind == "cmd_queue":
            channels[ch_name] = InProcessCmdChannel(maxlen=ch_spec.maxlen)
        elif ch_spec.kind == "event_bridge":
            channels[ch_name] = InProcessEventBridge(
                event_bus, allowlist=ch_spec.events or None
            )
    return channels
