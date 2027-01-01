from __future__ import annotations

import logging
import multiprocessing
import os
import time
from typing import Any, Callable, Optional

from framework.ipc.pipe_channels import PipeCmdSender, PipeEventReceiver
from framework.ipc.shm_slot import ShmDoubleBufferSlot, ShmSeqLockSlot, cleanup_stale_shm
from framework.runtime.channels import (
    ChannelRegistry,
    ShmSlotChannel,
    build_channel_registry,
)
from framework.runtime.descriptor import ModuleDescriptor
from framework.runtime.spec import DomainSpec, RuntimePlan
from framework.runtime.topology import TopologyPlan, validate_topology
from framework.runtime.worker import (
    DomainThreadRunner,
    build_in_process_channels,
    domain_worker_main,
)
from utils.log_util import log_print

logger = logging.getLogger(__name__)


class _ProcessDomainHandle:
    def __init__(
        self,
        domain_spec: DomainSpec,
        descriptors: list[ModuleDescriptor],
        *,
        config_path: str,
        raw_config: dict[str, Any],
        shm_owner: list[Any],
        topology: TopologyPlan,
    ) -> None:
        self.spec = domain_spec
        self._descriptors = descriptors
        self._config_path = config_path
        self._raw_config = raw_config
        self._shm_owner = shm_owner
        self._topology = topology
        self._ctx = multiprocessing.get_context("spawn")
        self._hb_shm: Optional[ShmSeqLockSlot[Any]] = None
        self._ctl_send: Optional[PipeCmdSender] = None
        self._evt_recv: Optional[PipeEventReceiver] = None
        self._proc = None
        self._owned_pipes: list[Any] = []
        self.channels: dict[str, Any] = {}
        self._started = False

    def start(self, *, wdt_feed: Callable[[], None]) -> None:
        if self._started:
            return

        self._hb_shm = ShmSeqLockSlot(
            size=64,
            codec="bytes",
            name=f"zw_hb_{self.spec.name}_{os.getpid()}_{time.monotonic_ns() & 0xFFFFFFFF:08x}",
            create=True,
        )
        self._shm_owner.append(self._hb_shm)

        ctl_recv_conn, ctl_send_conn = self._ctx.Pipe(duplex=False)
        evt_recv_conn, evt_send_conn = self._ctx.Pipe(duplex=False)
        self._ctl_send = PipeCmdSender(ctl_send_conn)
        self._evt_recv = PipeEventReceiver(evt_recv_conn)

        worker_channel_descriptors: list[dict[str, Any]] = []
        child_conns_to_close: list[Any] = [ctl_recv_conn, evt_send_conn]

        for ch_name, ch_spec in self.spec.channels.items():
            if ch_spec.kind == "slot":
                base_codec = ch_spec.codec if ch_spec.codec in ("json", "bytes") else "bytes"
                shm = ShmSeqLockSlot(size=ch_spec.bytes, codec=base_codec, create=True)
                self._shm_owner.append(shm)
                self.channels[ch_name] = ShmSlotChannel(shm, codec_spec=ch_spec.codec)
                worker_channel_descriptors.append({
                    "name": ch_name,
                    "kind": "slot",
                    "shm_name": shm.name,
                    "codec": ch_spec.codec,
                })
            elif ch_spec.kind == "frame_slot":
                fshm = ShmDoubleBufferSlot(max_bytes=ch_spec.max_bytes, create=True)
                self._shm_owner.append(fshm)
                self.channels[ch_name] = fshm
                worker_channel_descriptors.append({
                    "name": ch_name,
                    "kind": "frame_slot",
                    "shm_name": fshm.name,
                })
            elif ch_spec.kind == "cmd_queue":
                c_recv, c_send = self._ctx.Pipe(duplex=False)
                sender = PipeCmdSender(c_send)
                self._owned_pipes.append(sender)
                self.channels[ch_name] = sender
                child_conns_to_close.append(c_recv)
                worker_channel_descriptors.append({
                    "name": ch_name,
                    "kind": "cmd_queue",
                    "pipe_recv": c_recv,
                    "maxlen": ch_spec.maxlen,
                })
            elif ch_spec.kind == "event_bridge":
                worker_channel_descriptors.append({
                    "name": ch_name,
                    "kind": "event_bridge",
                })

        params = {
            "domain_spec": self.spec,
            "descriptors": self._descriptors,
            "config_path": self._config_path,
            "raw_config": self._raw_config,
            "hb_shm_name": self._hb_shm.name,
            "channel_descriptors": worker_channel_descriptors,
            "topology": self._topology,
            "ctl_recv": ctl_recv_conn,
            "evt_send": evt_send_conn,
            "ppid": os.getpid(),
        }
        try:
            self._proc = self._ctx.Process(
                target=domain_worker_main,
                args=(params,),
                name=f"domain-{self.spec.name}",
                daemon=True,
            )
            self._proc.start()
        except BaseException:
            self.stop()
            raise
        finally:
            for conn in child_conns_to_close:
                try:
                    conn.close()
                except OSError:
                    pass

        deadline = time.monotonic() + self.spec.startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            wdt_feed()
            msg = self._evt_recv.poll_once(timeout=0.1)
            while msg is not None:
                kind, payload = msg
                if kind == "LOG":
                    log_print(f"[{self.spec.name}] {payload}")
                elif kind == "ERROR":
                    self.stop()
                    raise RuntimeError(
                        f"Domain '{self.spec.name}' failed during startup:\n{payload}"
                    )
                elif kind == "READY":
                    ready = True
                    break
                msg = self._evt_recv.poll_once(timeout=0.0)
            if ready:
                break
            if not self._proc.is_alive():
                exitcode = self._proc.exitcode
                self.stop()
                raise RuntimeError(
                    f"Domain '{self.spec.name}' exited during startup (exitcode={exitcode})"
                )

        if not ready:
            self.stop()
            raise TimeoutError(
                f"Domain '{self.spec.name}' did not become ready within {self.spec.startup_timeout_s}s"
            )
        self._started = True

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def is_healthy(self, now_ns: Optional[int] = None) -> bool:
        if not self.is_alive() or self._hb_shm is None:
            return False
        hb_ns = self._hb_shm.read_heartbeat_ns()
        if hb_ns <= 0:
            return False
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        timeout_ns = int(self.spec.heartbeat_timeout_s * 1_000_000_000)
        return (now - hb_ns) < timeout_ns

    def poll(self, *, event_bus: Any = None) -> None:
        if self._evt_recv is not None:
            self._evt_recv.drain(
                event_bus=event_bus,
                on_log=lambda msg: log_print(f"[{self.spec.name}] {msg}"),
                on_error=lambda err: logger.error("Domain '%s' error:\n%s", self.spec.name, err),
            )

    def stop(self) -> None:
        self._started = False
        if self._ctl_send is not None:
            if self._proc is not None and self._proc.is_alive():
                try:
                    self._ctl_send.send_control("SHUTDOWN")
                except (BrokenPipeError, EOFError, OSError):
                    pass
            self._ctl_send.close()
            self._ctl_send = None
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=1.0)
            self._proc = None
        if self._evt_recv is not None:
            self._evt_recv.close()
            self._evt_recv = None
        for pipe in self._owned_pipes:
            pipe.close()
        self._owned_pipes.clear()
        self.channels.clear()
        self._hb_shm = None


class DomainSupervisor:
    def __init__(
        self,
        plan: RuntimePlan,
        *,
        config_path: str = "project_config.yaml",
        event_bus: Any = None,
        wdt_feed: Optional[Callable[[], None]] = None,
    ) -> None:
        self._plan = plan
        self.topology: TopologyPlan = validate_topology(plan)
        self._config_path = config_path
        self._event_bus = event_bus
        self._wdt_feed = wdt_feed or (lambda: None)

        self._owned_shms: list[Any] = []
        self._processes: dict[str, _ProcessDomainHandle] = {}
        self._threads: dict[str, DomainThreadRunner] = {}
        self._domain_channels: dict[str, dict[str, Any]] = {}
        self.core_channels: dict[str, Any] = {}

        core_spec = plan.domains.get("core")
        if core_spec is not None and core_spec.channels:
            core_ch = build_in_process_channels(core_spec, event_bus=event_bus)
            self._domain_channels["core"] = core_ch
            self.core_channels.update(core_ch)

        for name, spec in plan.domains.items():
            if name == "core":
                continue
            descs = plan.modules_by_domain.get(name, [])
            if spec.mode == "process":
                self._processes[name] = _ProcessDomainHandle(
                    spec,
                    descs,
                    config_path=config_path,
                    raw_config=plan.raw_config,
                    shm_owner=self._owned_shms,
                    topology=self.topology,
                )
            elif spec.mode == "thread":
                ch = build_in_process_channels(spec, event_bus=event_bus)
                self._domain_channels[name] = ch
                self.core_channels.update(ch)
                self._threads[name] = DomainThreadRunner(
                    spec,
                    descs,
                    config_path=config_path,
                    raw_config=plan.raw_config,
                    channels=ch,
                    topology=self.topology,
                    event_bus=event_bus,
                    wdt_feed=self._wdt_feed,
                )

    def start_all(self, *, wdt_feed: Optional[Callable[[], None]] = None) -> None:
        feed = wdt_feed or self._wdt_feed
        if self._processes:
            cleanup_stale_shm()
        try:
            for name, handle in self._processes.items():
                handle.start(wdt_feed=feed)
                self._domain_channels[name] = handle.channels
                self.core_channels.update(handle.channels)
            for runner in self._threads.values():
                runner.start(wdt_feed=feed)
        except Exception:
            self.stop_all()
            raise

    def domain_channels(self, domain_name: str) -> dict[str, Any]:
        return self._domain_channels.get(domain_name, {})

    def registry_for(self, endpoint: str) -> ChannelRegistry:
        return build_channel_registry(endpoint, self.core_channels, self.topology)

    def poll(self) -> None:
        for handle in self._processes.values():
            handle.poll(event_bus=self._event_bus)
        for name, runner in self._threads.items():
            err = runner.pop_error()
            if err:
                logger.error("Thread domain '%s' error:\n%s", name, err)

    def all_healthy(self, now_ns: Optional[int] = None) -> bool:
        for handle in self._processes.values():
            if handle.spec.critical and not handle.is_healthy(now_ns=now_ns):
                return False
        for runner in self._threads.values():
            if runner.spec.critical and not runner.is_healthy(now_ns=now_ns):
                return False
        return True

    def stop_all(self) -> None:
        for runner in self._threads.values():
            runner.stop()
        for handle in self._processes.values():
            handle.stop()
        try:
            for shm in self._owned_shms:
                try:
                    shm.close(unlink=True)
                except Exception:
                    logger.exception("Failed closing owned SHM")
        finally:
            self._owned_shms.clear()
        self.core_channels.clear()
        self._domain_channels.clear()
