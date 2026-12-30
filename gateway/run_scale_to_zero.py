"""Scale-to-zero idle detection and dormant-quiesce methods for GatewayRunner.

Split out of ``gateway/run_shutdown.py`` (moved code, no behaviour change); bound onto
``GatewayRunner`` via the mixin MRO. ``gateway.run`` internals are imported lazily inside
method bodies (import cycle), so ``patch("gateway.run.X")`` keeps intercepting them.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from gateway.config import PLATFORMS_WITHOUT_MESSAGING_INGRESS, Platform

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


class GatewayScaleToZeroMixin:
    """Idle detection, dormant-quiesce and redial-hold methods for GatewayRunner."""

    # Owned by GatewayRunner (gateway/run_runtime_init.py); declared for the mixin's own type check.
    _running: bool

    # Scale-to-zero idle detection / dormant-quiesce
    def _scale_to_zero_has_live_background_work(self) -> bool:
        """Live background work (delegations, processes, pending watchers) that must block a suspend.

        PERMANENT supervised watchers (_hermes_supervised_watcher, incl. the scale-to-zero watcher
        itself) are excluded, else this would be True forever and the gateway could never go dormant.
        """
        if any(
            not t.done() and not getattr(t, "_hermes_supervised_watcher", False)
            for t in self._background_tasks
        ):
            return True
        def _delegations_active() -> bool:
            from agent.subagents.background import active_count
            return active_count() > 0

        def _processes_active() -> bool:
            from terminal_backends.process_registry import process_registry
            return bool(process_registry.has_any_active() or process_registry.pending_watchers)

        for label, probe in (("async-delegation", _delegations_active), ("bg-work", _processes_active)):
            from gateway.run_shutdown import _log_suppressed
            with _log_suppressed(logging.DEBUG, f"scale-to-zero {label} check failed", exc_info=True):
                if probe():
                    return True
        return False

    @staticmethod
    def _gateway_cfg_section(name: str) -> Optional[dict]:
        """``gateway.<name>`` from the user config when it is a dict, else None (never raises)."""
        from gateway.run import _load_gateway_config
        try:
            user_cfg = _load_gateway_config()
            gw = user_cfg.get("gateway") if isinstance(user_cfg, dict) else None
            section = gw.get(name) if isinstance(gw, dict) else None
        except Exception:
            return None
        return section if isinstance(section, dict) else None

    def _scale_to_zero_idle_timeout_seconds(self) -> float:
        from gateway.scale_to_zero import parse_idle_timeout_seconds
        stz = self._gateway_cfg_section("scale_to_zero")
        return parse_idle_timeout_seconds(stz.get("idle_timeout_minutes") if stz else None)

    def _restart_loop_guard_config(self) -> tuple:
        """``(max_restarts, window_seconds, max_gap_seconds)`` for the restart-loop breaker.

        ``max_restarts <= 0`` disables it; ``max_gap_seconds`` is the longest spacing between
        restart-interrupted boots that still counts as one loop.
        """
        from gateway import restart_loop_guard as _rlg
        rlg = self._gateway_cfg_section("restart_loop_guard") or {}

        def _int_or(key: str, default: int, positive: bool) -> int:
            value = rlg.get(key)
            if isinstance(value, int) and (value > 0 or not positive):
                return value
            return default

        return (
            _int_or("max_restarts", _rlg.DEFAULT_MAX_RESTARTS, positive=False),
            _int_or("window_seconds", _rlg.DEFAULT_WINDOW_SECONDS, positive=True),
            _int_or("max_gap_seconds", _rlg.DEFAULT_MAX_GAP_SECONDS, positive=True),
        )

    def _scale_to_zero_active_messaging_platforms(self) -> list:
        """Return enabled or live messaging ingress platforms across served profiles.

        ``self.config`` belongs to the launch profile, while ``_profile_adapters`` holds
        live adapters for multiplexed secondary profiles. A direct secondary connection
        must block suspension just like a direct primary connection. A secondary adapter
        parked in ``_profile_failed_platforms`` (popped from ``_profile_adapters`` while a
        retryable fatal reconnects) is still served: suspending mid-reconnect would leave
        that reconnect unable to complete, so pending reconnects count as active too.

        config.platforms is pre-seeded with disabled placeholders, and the api_server is
        force-enabled on every hosted container (counting it silently disarmed the feature).
        """
        active = []

        def add_platform(platform: Platform) -> None:
            if platform.value not in PLATFORMS_WITHOUT_MESSAGING_INGRESS and platform not in active:
                active.append(platform)

        try:
            if self.config:
                for platform, platform_config in self.config.platforms.items():
                    if getattr(platform_config, "enabled", False):
                        add_platform(platform)
            for platform in getattr(self, "adapters", {}) or {}:
                add_platform(platform)
            for profile_adapters in (getattr(self, "_profile_adapters", {}) or {}).values():
                for platform in profile_adapters:
                    add_platform(platform)
            for profile_pending in (getattr(self, "_profile_failed_platforms", {}) or {}).values():
                for platform in profile_pending or {}:
                    add_platform(platform)
        except Exception:
            logger.debug(
                "scale-to-zero: active messaging platforms unreadable — staying awake",
                exc_info=True,
            )
            return ["<unavailable>"]
        return active

    @staticmethod
    def _relay_wake_url_or_none():
        from gateway.relay import relay_wake_url
        try:
            return relay_wake_url()
        except Exception:
            return None

    def _scale_to_zero_should_arm(self) -> bool:
        """Whether to start the idle watcher (D1/D11/§3.4(1))."""
        from gateway.scale_to_zero import messaging_is_relay_only_or_absent, scale_to_zero_enabled, should_arm
        return should_arm(
            enabled=scale_to_zero_enabled(),
            relay_only_or_absent=messaging_is_relay_only_or_absent(self._scale_to_zero_active_messaging_platforms()),
            wake_url=self._relay_wake_url_or_none())

    def _log_scale_to_zero_not_armed_reason(self) -> None:
        """One INFO line on why the idle watcher did NOT arm — only for an OPTED-IN instance."""
        from gateway.scale_to_zero import messaging_is_relay_only_or_absent, scale_to_zero_enabled
        try:
            if not scale_to_zero_enabled():
                return  # not opted in — normal, stay quiet
            active = [getattr(p, "value", p) for p in self._scale_to_zero_active_messaging_platforms()]
            logger.info(
                "scale-to-zero: NOT armed despite opt-in — relay_only_or_absent=%s (enabled platforms=%s), "
                "wake_url=%s. Need relay-only messaging + a registered wake URL.",
                messaging_is_relay_only_or_absent(active), active or "none",
                "set" if self._relay_wake_url_or_none() else "MISSING",
            )
        except Exception:
            logger.debug("scale-to-zero: not-armed reason logging failed", exc_info=True)

    def _scale_to_zero_is_idle(self) -> bool:
        from gateway.scale_to_zero import gateway_is_idle

        return gateway_is_idle(self)

    def _scale_to_zero_note_real_inbound(self) -> None:
        """Stamp real inbound and flip status back to running after a dormant wake.

        Internal completion/replay events deliberately do not call this (they must not keep an idle
        gateway awake).
        """
        self._last_inbound_at = time.time()
        if getattr(self, "_scale_to_zero_cooldown_until", 0.0) > 0:
            self._scale_to_zero_status(self._serving_state(), "scale-to-zero: status restore failed")
            self._scale_to_zero_cooldown_until = 0.0
            self._scale_to_zero_refusals = 0

    def _scale_to_zero_status(self, state: str, fail_msg: str) -> None:
        """Best-effort runtime status write; failures are debug-logged with ``fail_msg``."""
        try:
            self._update_runtime_status(state)
        except Exception:
            logger.debug(fail_msg, exc_info=True)

    def _relay_adapter_for_dormancy(self):
        """Return the connected RELAY adapter, if any (the one go_dormant targets)."""
        return self.adapters.get(Platform.RELAY)

    async def _scale_to_zero_watcher(self, interval: float = 30.0) -> None:
        """Watch for idle, drive the relay dormant, then self-suspend. On sustained idle: status
        `draining` (NOT _running=False), relay go_dormant() (socket close, NOT disconnect()), no
        mark_resume_pending (suspend preserves RAM), THEN suspend via the flaps socket — Fly autostop
        sees only INBOUND connections and would freeze mid-job. Without a flaps socket NAS brokers
        the stop through the stamped GATEWAY_RELAY_SLEEP_URL; with no lever at all the watcher
        abstains."""
        from gateway.scale_to_zero import messaging_is_relay_only_or_absent
        await asyncio.sleep(min(interval, 30.0))  # let startup settle
        while self._running:
            try:
                await asyncio.sleep(interval)
                if not self._running:
                    return
                if time.time() < self._scale_to_zero_cooldown_until or not self._scale_to_zero_is_idle():
                    continue
                # The arm gate ran once at boot. A direct adapter that came up since (profile
                # reconcile hot-adding a secondary, a re-enabled platform) owns a socket no wake
                # URL can revive, so the same gate is re-asked before every dormant sequence.
                active = self._scale_to_zero_active_messaging_platforms()
                if not messaging_is_relay_only_or_absent(active):
                    if not self._scale_to_zero_direct_platform_logged:
                        self._scale_to_zero_direct_platform_logged = True
                        logger.info(
                            "scale-to-zero: idle, but directly connected messaging platform(s) %s "
                            "hold a live socket that a suspended instance cannot wake from — staying "
                            "awake. Route them through the relay connector or disable them to allow "
                            "suspend.",
                            ", ".join(str(getattr(p, "value", p)) for p in active),
                        )
                    continue
                self._scale_to_zero_direct_platform_logged = False
                go_dormant = getattr(self._relay_adapter_for_dormancy(), "go_dormant", None)
                if not callable(go_dormant):
                    continue
                # Quiesce only when a suspend can follow: otherwise the re-dial after the socket
                # close just clears the flip again.
                from gateway.scale_to_zero import suspend_available
                if not suspend_available():
                    if not self._scale_to_zero_no_suspend_logged:
                        self._scale_to_zero_no_suspend_logged = True
                        logger.info(
                            "scale-to-zero: idle, but this platform offers no suspend lever (no "
                            "in-machine API and no brokered sleep URL); staying connected rather "
                            "than quiescing"
                        )
                    continue
                logger.info(
                    "scale-to-zero: gateway idle for >= %.0fs — going dormant "
                    "(relay buffered, socket closed) then self-suspending",
                    self._scale_to_zero_idle_timeout_seconds(),
                )
                self._scale_to_zero_status("draining", "scale-to-zero: status mark failed")
                # Both levers: the 1s dormant re-dial can beat either suspend and clear the flip.
                # Held BEFORE go_dormant, whose close arms it.
                if not self._scale_to_zero_hold_redial(True):
                    # Without the hold the re-dial can clear the flip before the stop lands, so
                    # refuse rather than suspend unprotected.
                    logger.warning(
                        "scale-to-zero: could not hold the relay re-dial — staying awake rather "
                        "than suspending unprotected"
                    )
                    self._scale_to_zero_abandon_suspend()
                    continue
                dormant_ok = True
                try:
                    result = go_dormant()
                    if asyncio.iscoroutine(result):
                        result = await result
                    # The going_idle ack. Without it inbound is NOT buffered, so suspending would
                    # freeze a live destination: the whole bug.
                    if result is not True:
                        dormant_ok = False
                        logger.warning(
                            "scale-to-zero: connector did not ack going_idle — staying awake "
                            "rather than freezing a live destination"
                        )
                except Exception:
                    dormant_ok = False
                    logger.debug("scale-to-zero: go_dormant failed", exc_info=True)
                # After a wake the drained inbound updates _last_inbound_at; give it a window so we
                # don't immediately re-go-dormant on the same idle reading before traffic lands.
                self._scale_to_zero_cooldown_until = time.time() + max(interval, 60.0)
                # Suspend ONLY after an ACKED quiesce (else inbound black-holes while we sleep), and
                # re-check idle — inbound may have landed during the quiesce await.
                if not dormant_ok:
                    self._scale_to_zero_abandon_suspend()
                    continue
                if not self._scale_to_zero_is_idle():
                    logger.info("scale-to-zero: inbound arrived during quiesce — skipping suspend")
                    self._scale_to_zero_abandon_suspend()
                    continue
                await self._scale_to_zero_self_suspend()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("scale-to-zero watcher iteration error", exc_info=True)

    async def _scale_to_zero_self_suspend(self) -> None:
        """Suspend this machine, in-guest where possible and via NAS otherwise (fail-awake).

        Called ONLY after a clean, acked go_dormant(), with the re-dial already held.
        """
        from gateway.scale_to_zero import (
            brokered_sleep_url, next_suspend_wait, request_brokered_suspend, self_suspend_available, suspend_self
        )
        try:
            if self_suspend_available():
                accepted = await self._suspend_after_status_goodbye(suspend_self)
                lever = "self-suspend"
                if accepted:
                    # flaps answers seconds BEFORE the kernel freezes, so the fence has to span
                    # that gap.
                    await self._scale_to_zero_await_freeze_gap()
                    self._scale_to_zero_hold_redial(False)
            else:
                # No in-guest API (Azure ACA): NAS holds the credential for the stop verb and
                # brokers it for us.
                url = brokered_sleep_url()
                if not url:
                    # The watcher held on our behalf; nothing is coming to freeze the machine, so
                    # a held supervisor would just stay offline.
                    self._scale_to_zero_abandon_suspend()
                    logger.debug(
                        "scale-to-zero: no suspend lever available — dormant without platform suspend"
                    )
                    return
                # The watcher already holds the supervisor across this call.
                accepted = await self._suspend_after_status_goodbye(request_brokered_suspend, url)
                lever = "brokered suspend"
            self._scale_to_zero_refusals, wait = next_suspend_wait(getattr(self, "_scale_to_zero_refusals", 0), accepted)
            if not accepted:
                self._scale_to_zero_abandon_suspend(wait)
                logger.warning(
                    "scale-to-zero: %s not accepted — machine stays awake (fail-awake); will "
                    "retry on the next idle window", lever,
                )
        except Exception:
            logger.debug("scale-to-zero: self-suspend failed", exc_info=True)
            self._scale_to_zero_abandon_suspend()

    async def _scale_to_zero_await_freeze_gap(self) -> None:
        """Hold the re-dial fence across the flaps-2xx -> kernel-freeze gap.

        Sliced on the WALL clock rather than one ``asyncio.sleep`` because a Fly suspend stops
        CLOCK_MONOTONIC while CLOCK_REALTIME keeps tracking host time. Measured on a Fly machine
        (gru, 2026-09-03) across a 252.219s freeze: ``time.monotonic()`` advanced 0.501s,
        ``time.time()`` advanced 252.219s. ``asyncio.sleep`` runs on ``loop.time()`` (monotonic),
        so a single sleep would resume with its REMAINDER after the wake and delay the drain
        re-dial by exactly that much, on every wake of every Fly agent.

        On the wall clock the deadline is already past by the time we resume, so the fence costs
        nothing after a freeze while still spanning the full gap before one. That decoupling is
        what lets FLY_FREEZE_GRACE_S be sized for the slowest (largest-RAM) machine.
        """
        from gateway.scale_to_zero import FLY_FREEZE_GRACE_S, FLY_FREEZE_GRACE_TICK_S
        deadline = time.time() + FLY_FREEZE_GRACE_S
        while time.time() < deadline:
            await asyncio.sleep(FLY_FREEZE_GRACE_TICK_S)

    def _scale_to_zero_abandon_suspend(self, wait: float = 60.0) -> None:
        """Undo a quiesce we are not going to follow with a suspend.

        All three together: a released supervisor still advertising `draining` reads as
        mid-shutdown until the next real inbound event, and an abort that skips the cooldown
        re-runs on every tick.
        """
        self._scale_to_zero_hold_redial(False)
        # Same guard as _exit_external_drain: a real shutdown drain must win, so never resurrect
        # a stopping gateway to `running`.
        if not getattr(self, "_draining", False) and self._running:
            self._scale_to_zero_status(self._serving_state(), "scale-to-zero: status restore failed")
        # An abort before the cooldown is set would otherwise retry every tick.
        self._scale_to_zero_cooldown_until = max(
            self._scale_to_zero_cooldown_until, time.time() + wait
        )

    def _scale_to_zero_hold_redial(self, held: bool) -> bool:
        """Hold or release the relay's reconnect supervisor. Returns whether the transport actually
        took it, so the caller can refuse to suspend without the protection rather than fail open."""
        try:
            adapter = self._relay_adapter_for_dormancy()
            if adapter is None:
                return False
            method = getattr(adapter, "hold_redial" if held else "release_redial", None)
            if not callable(method):
                return False
            # Trust the adapter's answer rather than the absence of an exception: it deliberately
            # never raises, so "did not throw" proves nothing.
            return method() is True
        except Exception:
            logger.debug("scale-to-zero: redial hold toggle failed", exc_info=True)
            return False
