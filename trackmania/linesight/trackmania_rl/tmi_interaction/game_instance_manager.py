"""
This file implements the main logic to interact with the game, via the GameInstanceManager class.

The entry point is the rollout() function.

Given a map and a policy, this function will:
    - if necessary, start or restart the game
    - if necessary, load the map
    - start a Trackmania run
    - apply the policy at every step
    - collect various statistics
    - stop the run if the race is finished or the agent is not making progress anymore
    - return the results of the full run which can be used to train the agent elsewhere

/!\
This file has first been implemented for TMI 1.4.3 which was neither suited for regular interruptions forced by the
exploration policy nor to synchronize visual frames and game engine steps. Through small incremental modifications, the
file has become complex.
It is possible that some parts of the file are not necessary since the transition to TMI 2.1.4. We have chosen to focus
our attention elsewhere, because "If it works don't touch it.".
Contributions are welcome to simplify this part of the code.
"""

import ctypes
import json
import math
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List

import cv2
import numba
import numpy as np
import numpy.typing as npt
import psutil

from tminterface.structs import SimStateData

from config_files import config_copy, user_config
from trackmania_rl import contact_materials, map_loader, utilities
from trackmania_rl.tmi_interaction.curriculum import Curriculum
from trackmania_rl.tmi_interaction.launch_assist import assisted_action
from trackmania_rl.tmi_interaction.tminterface2 import MessageType, TMInterface

if config_copy.is_linux:
    from xdo import Xdo
else:
    import win32.lib.win32con as win32con
    import win32com.client
    import win32gui
    import win32process


def _set_window_focus(trackmania_window):
    # https://stackoverflow.com/questions/14295337/win32gui-setactivewindow-error-the-specified-procedure-could-not-be-found
    # Focus is best effort. Windows raises when the calling process is not allowed
    # to steal the foreground, and an exception here used to kill the collector
    # process inside launch_game, which left the learner waiting forever.
    try:
        if config_copy.is_linux:
            Xdo().activate_window(trackmania_window)
        else:
            shell = win32com.client.Dispatch("WScript.Shell")
            shell.SendKeys("%")
            win32gui.SetForegroundWindow(trackmania_window)
    except Exception as exc:
        print(f"Could not focus game window hwnd={trackmania_window}: {exc}", flush=True)


def ensure_not_minimized(trackmania_window):
    if config_copy.is_linux:
        Xdo().map_window(trackmania_window)
    else:
        if win32gui.IsIconic(
            trackmania_window
        ):  # https://stackoverflow.com/questions/54560987/restore-window-without-setting-to-foreground
            win32gui.ShowWindow(trackmania_window, win32con.SW_RESTORE)  # Unminimize window


GAME_WINDOW_CLIENT_WIDTH = 800
GAME_WINDOW_CLIENT_HEIGHT = 600
GAME_WINDOW_LEFT = 20
GAME_WINDOW_TOP = 20


class _WindowRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def force_windowed(trackmania_window):
    """Give a TrackMania window a real title bar and an 800x600 client area.

    TMInterface can bring the game up borderless, always-on-top and pinned at the
    top left of the screen. That looks like fullscreen, cannot be moved, sits
    above everything, and makes the desktop feel frozen. This converts it into a
    normal window and is safe to call repeatedly: it does nothing once the style
    and the client size are already correct.
    """
    if config_copy.is_linux:
        return
    try:
        style = win32gui.GetWindowLong(trackmania_window, win32con.GWL_STYLE)
        ex_style = win32gui.GetWindowLong(trackmania_window, win32con.GWL_EXSTYLE)
        client_left, client_top, client_right, client_bottom = win32gui.GetClientRect(trackmania_window)
    except Exception:
        return

    wanted_style = (
        style
        | win32con.WS_CAPTION
        | win32con.WS_THICKFRAME
        | win32con.WS_SYSMENU
        | win32con.WS_MINIMIZEBOX
    ) & ~win32con.WS_POPUP
    wanted_ex_style = ex_style & ~win32con.WS_EX_TOPMOST & ~win32con.WS_EX_TOOLWINDOW

    already_windowed = (
        style == wanted_style
        and ex_style == wanted_ex_style
        and client_right == GAME_WINDOW_CLIENT_WIDTH
        and client_bottom == GAME_WINDOW_CLIENT_HEIGHT
    )
    if already_windowed:
        return

    win32gui.SetWindowLong(trackmania_window, win32con.GWL_STYLE, wanted_style)
    win32gui.SetWindowLong(trackmania_window, win32con.GWL_EXSTYLE, wanted_ex_style)

    rect = _WindowRect(0, 0, GAME_WINDOW_CLIENT_WIDTH, GAME_WINDOW_CLIENT_HEIGHT)
    ctypes.windll.user32.AdjustWindowRectEx(ctypes.byref(rect), wanted_style, False, wanted_ex_style)
    win32gui.SetWindowPos(
        trackmania_window,
        win32con.HWND_NOTOPMOST,
        GAME_WINDOW_LEFT,
        GAME_WINDOW_TOP,
        rect.right - rect.left,
        rect.bottom - rect.top,
        win32con.SWP_FRAMECHANGED | win32con.SWP_SHOWWINDOW,
    )
    win32gui.ShowWindow(trackmania_window, win32con.SW_SHOWNOACTIVATE)
    print(f"Forced windowed mode on hwnd={trackmania_window}", flush=True)



@numba.njit
def update_current_zone_idx(
    current_zone_idx: int,
    zone_centers: npt.NDArray,
    sim_state_position: npt.NDArray,
    max_allowable_distance_to_virtual_checkpoint: float,
    next_real_checkpoint_positions: npt.NDArray,
    max_allowable_distance_to_real_checkpoint: npt.NDArray,
):
    d1 = np.linalg.norm(zone_centers[current_zone_idx + 1] - sim_state_position)
    d2 = np.linalg.norm(zone_centers[current_zone_idx] - sim_state_position)
    d3 = np.linalg.norm(zone_centers[current_zone_idx - 1] - sim_state_position)
    d4 = np.linalg.norm(next_real_checkpoint_positions[current_zone_idx] - sim_state_position)
    while (
        d1 <= d2
        and d1 <= max_allowable_distance_to_virtual_checkpoint
        and current_zone_idx
        < len(zone_centers) - 1 - config_copy.n_zone_centers_extrapolate_after_end_of_map  # We can never enter the final virtual zone
        and d4 < max_allowable_distance_to_real_checkpoint[current_zone_idx]
    ):
        # Move from one virtual zone to another
        current_zone_idx += 1
        d2, d3 = d1, d2
        d1 = np.linalg.norm(zone_centers[current_zone_idx + 1] - sim_state_position)
        d4 = np.linalg.norm(next_real_checkpoint_positions[current_zone_idx] - sim_state_position)
    while current_zone_idx >= 2 and d3 < d2 and d3 <= max_allowable_distance_to_virtual_checkpoint:
        current_zone_idx -= 1
        d1, d2 = d2, d3
        d3 = np.linalg.norm(zone_centers[current_zone_idx - 1] - sim_state_position)
    return current_zone_idx


class GameInstanceManager:
    def __init__(
        self,
        game_spawning_lock,
        running_speed=1,
        run_steps_per_action=10,
        max_overall_duration_ms=2000,
        max_minirace_duration_ms=2000,
        tmi_port=None,
        shared_connected=None,
        curriculum_path=None,
    ):
        # Create TMInterface we will be using to interact with the game client
        self.iface = None
        self.latest_tm_engine_speed_requested = 1
        self.running_speed = running_speed
        self.run_steps_per_action = run_steps_per_action
        self.max_overall_duration_ms = max_overall_duration_ms
        self.max_minirace_duration_ms = max_minirace_duration_ms
        self.timeout_has_been_set = False
        self.msgtype_response_to_wakeup_TMI = None
        self.latest_map_path_requested = -2
        self.last_rollout_crashed = False
        self.last_game_reboot = time.perf_counter()
        self.UI_disabled = False
        self.tmi_port = tmi_port
        self.tm_process_id = None
        self.tm_window_id = None
        self.start_states = {}
        self.curriculum = Curriculum(
            enabled=config_copy.curriculum_enabled,
            spacing_zones=config_copy.curriculum_state_spacing_m * 2,
            max_states=config_copy.curriculum_max_states,
            start_line_fraction=config_copy.curriculum_start_line_fraction,
            min_speed=config_copy.curriculum_capture_min_speed_m_per_s,
            frontier_window=config_copy.curriculum_frontier_window,
            first_capture_zone=config_copy.n_zone_centers_extrapolate_before_start_of_map
            + config_copy.curriculum_first_capture_m * 2,
            frontier_fraction=config_copy.curriculum_frontier_fraction,
            min_forward_speed=config_copy.curriculum_capture_min_forward_speed_m_per_s,
            finish_margin_zones=config_copy.curriculum_finish_margin_m * 2,
            seed_map_substring=getattr(config_copy, "boost_seed_map_substring", None),
            seed_zone_range=getattr(config_copy, "boost_seed_zone_range", None),
            seed_capture_spacing_zones=getattr(config_copy, "boost_seed_capture_spacing_zones", 1),
            seed_start_fraction=getattr(config_copy, "boost_seed_start_fraction", 0.0),
            seed_spawn_zone_range=getattr(config_copy, "boost_seed_spawn_zone_range", None),
            takeoff_seed_map_substring=getattr(config_copy, "takeoff_seed_map_substring", None),
            takeoff_seed_zone_range=getattr(config_copy, "takeoff_seed_zone_range", None),
            takeoff_seed_capture_spacing_zones=getattr(config_copy, "takeoff_seed_capture_spacing_zones", 1),
            takeoff_seed_start_fraction=getattr(config_copy, "takeoff_seed_start_fraction", 0.0),
            takeoff_seed_spawn_zone_range=getattr(config_copy, "takeoff_seed_spawn_zone_range", None),
            final_seed_map_substring=getattr(config_copy, "final_seed_map_substring", None),
            final_seed_zone_range=getattr(config_copy, "final_seed_zone_range", None),
            final_seed_capture_spacing_zones=getattr(config_copy, "final_seed_capture_spacing_zones", 1),
            final_seed_start_fraction=getattr(config_copy, "final_seed_start_fraction", 0.0),
            final_seed_spawn_zone_range=getattr(config_copy, "final_seed_spawn_zone_range", None),
        )
        if curriculum_path is not None:
            self.curriculum.persistence_path = Path(curriculum_path)
            try:
                if self.curriculum.load_from_file(
                    self.curriculum.persistence_path, state_factory=lambda raw: SimStateData(raw)
                ):
                    print(
                        f"curriculum: loaded {self.curriculum.persistence_path} "
                        f"({sum(len(per_map) for per_map in self.curriculum.states.values())} states, "
                        f"{self.curriculum.n_captured} captures)",
                        flush=True,
                    )
                else:
                    print(f"curriculum: no state file at {self.curriculum.persistence_path}; starting fresh", flush=True)
            except Exception as exc:
                # A bad file must not kill training: the checked-in ladder is a
                # convenience, not the policy weights. Keep the empty ladder.
                print(f"curriculum: could not load {self.curriculum.persistence_path}: {type(exc).__name__}: {exc}", flush=True)
        self.chosen_start_state = None
        self.chosen_start_zone_idx = None
        self.game_spawning_lock = game_spawning_lock
        self.game_activated = False
        self.spawn_lock_held = False
        self.shared_connected = shared_connected
        self.startup_barrier_passed = False
        self.pending_first_msgtype = None
        # Read-only diagnostic telemetry. When telemetry_path is set, each rollout
        # appends one JSON line with per-action rows and a final summary. Disabled
        # by default, so it changes nothing for normal training runs.
        self.telemetry_path = None
        self._telemetry_rows = []
        self._telemetry_seq = 0
        self._last_race_time_at_last_real_zone_ms = None

    def get_tm_window_id(self):
        assert self.tm_process_id is not None

        if config_copy.is_linux:
            self.tm_window_id = None
            while self.tm_window_id is None:  # This outer while is for the edge case where the window may not have had time to be launched
                window_search_depth = 1
                while True:  # This inner while is to try and find the right depth of the window in Xdo().search_windows()
                    c1 = set(Xdo().search_windows(winname=b"TrackMania Modded", max_depth=window_search_depth + 1))
                    c2 = set(Xdo().search_windows(winname=b"TrackMania Modded", max_depth=window_search_depth))
                    c1 = {w_id for w_id in c1 if Xdo().get_pid_window(w_id) == self.tm_process_id}
                    c2 = {w_id for w_id in c2 if Xdo().get_pid_window(w_id) == self.tm_process_id}
                    c1_diff_c2 = c1.difference(c2)
                    if len(c1_diff_c2) == 1:
                        self.tm_window_id = c1_diff_c2.pop()
                        break
                    elif (
                        len(c1_diff_c2) == 0 and len(c1) > 0
                    ) or window_search_depth >= 10:  # 10 is an arbitrary cutoff in this search we do not fully understand
                        print(
                            "Warning: Worker could not find the window of the game it just launched, stopped at window_search_depth",
                            window_search_depth,
                        )
                        break
                    window_search_depth += 1
        else:

            def get_hwnds_for_pid(pid):
                def callback(hwnd, hwnds):
                    _, found_pid = win32process.GetWindowThreadProcessId(hwnd)

                    if found_pid == pid:
                        hwnds.append(hwnd)
                    return True

                hwnds = []
                win32gui.EnumWindows(callback, hwnds)
                return hwnds

            while True:
                for hwnd in get_hwnds_for_pid(self.tm_process_id):
                    if win32gui.GetWindowText(hwnd).startswith("Track"):
                        self.tm_window_id = hwnd
                        return
                # else:
                #     raise Exception("Could not find TmForever window id.")

    def is_tm_process(self, process: psutil.Process) -> bool:
        try:
            return process.name().startswith("TmForever")
        except psutil.NoSuchProcess:
            return False

    def get_tm_pids(self) -> List[int]:
        return [process.pid for process in psutil.process_iter() if self.is_tm_process(process)]

    def launch_game(self):
        self.tm_process_id = None

        if (not config_copy.is_linux) and os.environ.get("LINESIGHT_ATTACH_EXISTING") == "1":
            existing_pid = self.find_existing_game_for_port()
            if existing_pid is not None:
                print(f"Attaching to existing game pid={existing_pid} on port {self.tmi_port}", flush=True)
                self.tm_process_id = existing_pid
                self.last_game_reboot = time.perf_counter()
                self.latest_map_path_requested = -1
                self.msgtype_response_to_wakeup_TMI = None
                self.get_tm_window_id()
                if self.tm_window_id is not None:
                    ensure_not_minimized(self.tm_window_id)
                    force_windowed(self.tm_window_id)
                return

        if config_copy.is_linux:
            self.game_spawning_lock.acquire()
            pid_before = self.get_tm_pids()
            os.system(str(user_config.linux_launch_game_path) + " " + str(self.tmi_port))
            while True:
                pid_after = self.get_tm_pids()
                tmi_pid_candidates = set(pid_after) - set(pid_before)
                if len(tmi_pid_candidates) > 0:
                    assert len(tmi_pid_candidates) == 1
                    break
            self.tm_process_id = list(tmi_pid_candidates)[0]
        else:
            launch_string = (
                'powershell -executionPolicy bypass -command "& {'
                f" $process = start-process -FilePath '{user_config.windows_TMLoader_path}'"
                " -PassThru -ArgumentList "
                f'\'run TmForever "{user_config.windows_TMLoader_profile_name}" /configstring=\\"set custom_port {self.tmi_port}\\"\';'
                ' echo exit $process.id}"'
            )

            if not self.spawn_lock_held:
                # On Windows, launching several TMLoader instances at the same time makes some games
                # hang before TMInterface opens its port. Hold the shared lock until the port answers.
                self.game_spawning_lock.acquire()
                self.spawn_lock_held = True

            tmi_process_id = int(subprocess.check_output(launch_string).decode().split("\r\n")[1])
            while self.tm_process_id is None:
                output = subprocess.check_output(
                    [
                        "powershell",
                        "-Command",
                        "Get-CimInstance Win32_Process | "
                        "Where-Object {$_.Name -eq 'TmForever.exe'} | "
                        "ForEach-Object { \"$($_.Name) $($_.ParentProcessId) $($_.ProcessId)\" }"
                    ],
                    text=True,
                )

                tm_processes = output.strip().splitlines()
                for process in tm_processes:
                    name, parent_id, process_id = process.split()
                    parent_id = int(parent_id)
                    process_id = int(process_id)
                    if parent_id == tmi_process_id:
                        self.tm_process_id = process_id
                        break

        print(f"Found Trackmania process id: {self.tm_process_id=}")
        self.last_game_reboot = time.perf_counter()
        self.latest_map_path_requested = -1
        self.msgtype_response_to_wakeup_TMI = None
        while not self.is_game_running():
            time.sleep(0)

        self.get_tm_window_id()
        if self.tm_window_id is not None:
            ensure_not_minimized(self.tm_window_id)
            force_windowed(self.tm_window_id)
            if not config_copy.is_linux:
                # A game that never receives foreground focus can come up with a TMInterface
                # listener that accepts TCP connections but never services them, so register()
                # succeeds and the connect sync never arrives. The only focus call in this file
                # happens after the first frame request, which such a game never sends, so focus
                # each freshly launched window once here to break that deadlock.
                _set_window_focus(self.tm_window_id)

    def is_game_running(self):
        return (self.tm_process_id is not None) and (self.tm_process_id in (p.pid for p in psutil.process_iter()))

    def find_existing_game_for_port(self):
        """Return the pid of a TmForever started with this manager's custom port."""
        port_flag = f"custom_port {self.tmi_port}"
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            if proc.info["name"] != "TmForever.exe":
                continue
            if port_flag in " ".join(proc.info["cmdline"] or []):
                return proc.info["pid"]
        return None

    def close_game(self):
        self.timeout_has_been_set = False
        self.game_activated = False
        assert self.tm_process_id is not None
        if config_copy.is_linux:
            os.system("kill -9 " + str(self.tm_process_id))
        else:
            os.system(f"taskkill /PID {self.tm_process_id} /f")
        while self.is_game_running():
            time.sleep(0)

    def ensure_game_launched(self):
        if not self.is_game_running():
            print("Game not found. Restarting TMInterface.")
            self.launch_game()

    def release_spawn_lock(self):
        if self.spawn_lock_held:
            try:
                self.game_spawning_lock.release()
            except Exception:
                pass
            self.spawn_lock_held = False

    def _read_first_message(self, timeout_s=60.0):
        """Read the first message of a session, or return None if none arrives.

        A game that lost its boot race can accept the TCP connection while its
        TMInterface server never services it: register() succeeds, but the connect
        sync never arrives and the collector would wait forever. A bounded read
        turns that invisible hang into a detectable failed launch.
        """
        if self.iface is None:
            return None
        restore_pack = struct.pack("q", int(config_copy.tmi_protection_timeout_s * 1000))
        self.iface.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("q", int(timeout_s * 1000)))
        try:
            return self.iface._read_int32()
        except (TimeoutError, socket.timeout):
            return None
        finally:
            try:
                self.iface.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, restore_pack)
            except OSError:
                pass

    def _wait_for_startup_barrier(self):
        """Wait until every collector has a fully loaded, idle game.

        On this machine, launching a new game while earlier instances already run
        at full speed makes it hang before TMInterface opens its port. Each game
        therefore loads, pauses, and only then lets the next one start.
        """
        if self.shared_connected is None:
            return
        target = config_copy.gpu_collectors_count
        with self.shared_connected.get_lock():
            self.shared_connected.value += 1
            connected = self.shared_connected.value
        print(f"Startup barrier: {connected}/{target} collectors connected", flush=True)
        wait_start = time.perf_counter()
        while connected < target:
            if time.perf_counter() - wait_start > 240:
                print(f"Startup barrier timed out at {connected}/{target} collectors", flush=True)
                return
            time.sleep(0.5)
            connected = self.shared_connected.value
        print(f"Startup barrier released at {connected}/{target} collectors", flush=True)

    def grab_screen(self):
        return self.iface.get_frame(config_copy.W_downsized, config_copy.H_downsized)

    def request_speed(self, requested_speed: float):
        self.iface.set_speed(requested_speed)
        self.latest_tm_engine_speed_requested = requested_speed

    def request_inputs(self, action_idx: int, rollout_results: Dict):
        self.iface.set_input_state(**config_copy.inputs[action_idx])

    def request_map(self, map_path: str, zone_centers: npt.NDArray):
        self.latest_map_path_requested = map_path
        if user_config.is_linux:
            map_path = map_path.replace("\\", "/")
        else:
            map_path = map_path.replace("/", "\\")
        map_loader.hide_personal_record_replay(map_path, True)
        self.iface.execute_command(f"map {map_path}")
        self.UI_disabled = False
        (
            self.next_real_checkpoint_positions,
            self.max_allowable_distance_to_real_checkpoint,
        ) = map_loader.sync_virtual_and_real_checkpoints(zone_centers, map_path)
        # The finish arch, in virtual zone index terms. The reference polyline
        # runs past the arch, so the end of the polyline is not the finish.
        self.latest_finish_zone_idx = map_loader.find_finish_zone_idx(zone_centers, map_path)

    def rollout(self, exploration_policy: Callable, map_path: str, zone_centers: npt.NDArray, update_network: Callable):
        (
            zone_transitions,
            distance_between_zone_transitions,
            distance_from_start_track_to_prev_zone_transition,
            normalized_vector_along_track_axis,
        ) = map_loader.precalculate_virtual_checkpoints_information(zone_centers)

        # Index of the finish arch, in virtual zone index terms. It comes from
        # the map's own checkpoint blocks: the reference polyline keeps going
        # for another 241 m after the arch on A13, so the end of the polyline
        # is not the finish line. update_current_zone_idx can never exceed the
        # last real zone because it refuses to enter the virtual zones
        # extrapolated after the end of the map.
        finish_zone_idx = getattr(self, "latest_finish_zone_idx", None)
        if finish_zone_idx is None:
            finish_zone_idx = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1

        self.ensure_game_launched()
        if time.perf_counter() - self.last_game_reboot > config_copy.game_reboot_interval:
            self.close_game()
            self.iface = None
            self.launch_game()

        end_race_stats = {
            "cp_time_ms": [0],
        }

        instrumentation__answer_normal_step = 0
        instrumentation__answer_action_step = 0
        instrumentation__between_run_steps = 0
        instrumentation__grab_frame = 0
        instrumentation__request_inputs_and_speed = 0
        instrumentation__exploration_policy = 0
        instrumentation__convert_frame = 0
        instrumentation__grab_floats = 0

        self.chosen_start_state, self.chosen_start_zone_idx = self.curriculum.select(
            map_path, self.start_states.get(map_path)
        )

        rollout_results = {
            "current_zone_idx": [],
            "frames": [],
            "input_w": [],
            "actions": [],
            "action_was_greedy": [],
            "action_was_assisted": [],
            "car_gear_and_wheels": [],
            "q_values": [],
            "meters_advanced_along_centerline": [],
            "state_float": [],
            "furthest_zone_idx": 0,
            # A lap that starts from a curriculum state is not a lap time that
            # can be compared with the author time, so it must not become the
            # saved best run.
            "started_from_line": self.chosen_start_zone_idx is None,
        }

        last_progress_improvement_ms = 0
        if self.chosen_start_state is not None:
            last_progress_improvement_ms = int(getattr(self.chosen_start_state, "race_time", 0))

        if (self.iface is None) or (not self.iface.registered):
            assert self.msgtype_response_to_wakeup_TMI is None
            print("Initialize connection to TMInterface ")
            self.iface = TMInterface(self.tmi_port)

            connection_attempts_start_time = time.perf_counter()
            last_connection_error_message_time = time.perf_counter()
            while True:
                try:
                    self.iface.register(config_copy.tmi_protection_timeout_s)
                    self.release_spawn_lock()
                    self.pending_first_msgtype = self._read_first_message()
                    if self.pending_first_msgtype is None:
                        print("Game accepted the connection but never answered, restarting it", flush=True)
                        if self.is_game_running():
                            self.close_game()
                        time.sleep(2)
                        self.iface = None
                        self.launch_game()
                        self.iface = TMInterface(self.tmi_port)
                        connection_attempts_start_time = time.perf_counter()
                        last_connection_error_message_time = time.perf_counter()
                        continue
                    break
                except ConnectionRefusedError as e:
                    current_time = time.perf_counter()
                    if current_time - last_connection_error_message_time > 1:
                        print(f"Connection to TMInterface unsuccessful for {current_time - connection_attempts_start_time:.1f}s")
                        last_connection_error_message_time = current_time
                    if (not self.is_game_running()) or (current_time - connection_attempts_start_time > 90):
                        print("Game did not open its TMInterface port, restarting it", flush=True)
                        self.release_spawn_lock()
                        if self.is_game_running():
                            self.close_game()
                        self.iface = None
                        self.launch_game()
                        self.iface = TMInterface(self.tmi_port)
                        connection_attempts_start_time = time.perf_counter()
                        last_connection_error_message_time = time.perf_counter()
        else:
            assert self.msgtype_response_to_wakeup_TMI is not None or self.last_rollout_crashed

            self.request_speed(self.running_speed)
            if self.msgtype_response_to_wakeup_TMI is not None:
                self.iface._respond_to_call(self.msgtype_response_to_wakeup_TMI)
                self.msgtype_response_to_wakeup_TMI = None

        self.last_rollout_crashed = False

        # Last known grounded wheel count, tracked per rollout for the final-straight rule
        self._airborne_streak_ms = 0
        self._prev_grounded = 4
        _time = -3000
        current_zone_idx = config_copy.n_zone_centers_extrapolate_before_start_of_map
        if self.chosen_start_zone_idx is not None:
            # A curriculum rollout starts in the middle of the track: the zone
            # index used for rewards and inputs must match the start position,
            # otherwise the first steps are measured against the start line.
            current_zone_idx = min(
                self.chosen_start_zone_idx,
                len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1,
            )

        give_up_signal_has_been_sent = False
        this_rollout_has_seen_t_negative = False
        this_rollout_is_finished = False
        n_th_action_we_compute = 0
        compute_action_asap = False
        compute_action_asap_floats = False
        frame_expected = False
        map_change_requested_time = math.inf

        last_known_simulation_state = None
        pc = 0
        pc5 = 0
        floats = None
        distance_since_track_begin = 0
        sim_state_car_gear_and_wheels = None

        try:
            while not this_rollout_is_finished:
                if compute_action_asap_floats:
                    pc2 = time.perf_counter_ns()

                    sim_state_race_time = last_known_simulation_state.race_time
                    sim_state_dyna_current = last_known_simulation_state.dyna.current_state
                    sim_state_mobil = last_known_simulation_state.scene_mobil
                    sim_state_mobil_engine = sim_state_mobil.engine
                    simulation_wheels = last_known_simulation_state.simulation_wheels
                    wheel_state = [simulation_wheels[i].real_time_state for i in range(4)]
                    sim_state_position = np.array(
                        sim_state_dyna_current.position,
                        dtype=np.float32,
                    )  # (3,)
                    sim_state_orientation = sim_state_dyna_current.rotation.to_numpy().T  # (3, 3)
                    sim_state_velocity = np.array(
                        sim_state_dyna_current.linear_speed,
                        dtype=np.float32,
                    )  # (3,)
                    sim_state_angular_speed = np.array(
                        sim_state_dyna_current.angular_speed,
                        dtype=np.float32,
                    )  # (3,)

                    gearbox_state = sim_state_mobil.gearbox_state
                    counter_gearbox_state = 0
                    if gearbox_state != 0 and len(rollout_results["car_gear_and_wheels"]) > 0:
                        counter_gearbox_state = 1 + rollout_results["car_gear_and_wheels"][-1][15]

                    sim_state_car_gear_and_wheels = np.array(
                        [
                            *(ws.is_sliding for ws in wheel_state),  # Bool
                            *(ws.has_ground_contact for ws in wheel_state),  # Bool
                            *(ws.damper_absorb for ws in wheel_state),  # 0.005 min, 0.15 max, 0.01 typically
                            gearbox_state,  # Bool, except 2 at startup
                            sim_state_mobil_engine.gear,  # 0 -> 5 approx
                            sim_state_mobil_engine.actual_rpm,  # 0-10000 approx
                            counter_gearbox_state,  # Up to typically 28 when changing gears
                            *(
                                i == contact_materials.physics_behavior_fromint[ws.contact_material_id & 0xFFFF]
                                for ws in wheel_state
                                for i in range(config_copy.n_contact_material_physics_behavior_types)
                            ),
                        ],
                        dtype=np.float32,
                    )
                    if sim_state_position[1] > config_copy.deck_height:
                        current_zone_idx = update_current_zone_idx(
                            current_zone_idx,
                            zone_centers,
                            sim_state_position,
                            config_copy.max_allowable_distance_to_virtual_checkpoint,
                            self.next_real_checkpoint_positions,
                            self.max_allowable_distance_to_real_checkpoint,
                        )

                    if current_zone_idx > rollout_results["furthest_zone_idx"]:
                        last_progress_improvement_ms = sim_state_race_time
                        rollout_results["furthest_zone_idx"] = current_zone_idx
                        # Component of the velocity along the track direction:
                        # a spun or reversing car is rejected even if its speed
                        # magnitude is high.
                        forward_speed = float(
                            sim_state_velocity.dot(normalized_vector_along_track_axis[current_zone_idx - 1])
                        )
                        store_into_curriculum = True
                        if (
                            getattr(config_copy, "curriculum_health_filter_enabled", False)
                            and current_zone_idx >= getattr(config_copy, "curriculum_health_min_zone", 5400)
                        ):
                            grounded = int(sum(1 for ws in wheel_state if ws.has_ground_contact))
                            line_idx = min(max(current_zone_idx - 1, 0), len(zone_centers) - 1)
                            line_pt_y = float(zone_centers[line_idx][1])
                            height_delta = float(sim_state_position[1] - line_pt_y)
                            x_center = float(getattr(config_copy, "curriculum_platform_x_center", 368.0))
                            platform_half = float(getattr(config_copy, "curriculum_platform_half_width_m", 18.0))
                            min_grounded = int(getattr(config_copy, "curriculum_min_wheels_grounded", 3))
                            min_delta = float(getattr(config_copy, "curriculum_height_delta_min_m", -2.0))
                            if (
                                grounded < min_grounded
                                or height_delta < min_delta
                                or abs(float(sim_state_position[0]) - x_center) > platform_half
                            ):
                                store_into_curriculum = False
                                print(
                                    f"curriculum: state rejected zone={current_zone_idx} "
                                    f"grounded={grounded} height_delta={height_delta:.2f} x={float(sim_state_position[0]):.1f}",
                                    flush=True,
                                )
                        if store_into_curriculum and self.curriculum.note_progress(
                            map_path,
                            current_zone_idx,
                            float(np.linalg.norm(sim_state_velocity)),
                            last_known_simulation_state,
                            forward_speed=forward_speed,
                            finish_zone=finish_zone_idx,
                        ):
                            print(self.curriculum.summary(map_path), flush=True)

                    # Step 4: capture the takeoff frame. Only acts on the A13 launch
                    # window (zones 4780-5130 by default). Stores the heading error
                    # and lateral velocity at that frame, and a small negative bonus.
                    # The ground latch is updated on every frame, outside the
                    # window test: it used to be updated inside the
                    # "self._prev_grounded > 0" guard, so the first airborne
                    # frame (which is every rollout's first frame, the car
                    # spawns airborne) latched the detector off for the rest of
                    # the rollout and the shaping never fired at all.
                    grounded_now = int(sum(1 for ws in wheel_state if ws.has_ground_contact))
                    if getattr(config_copy, "takeoff_shaping_enabled", True) and self._prev_grounded > 0:
                        if grounded_now == 0 and config_copy.takeoff_zone_lo <= current_zone_idx <= config_copy.takeoff_zone_hi:
                            axis_idx = min(max(current_zone_idx - 1, 0), len(normalized_vector_along_track_axis) - 1)
                            axis_vec = normalized_vector_along_track_axis[axis_idx]
                            right = self._line_right_vector(axis_vec)
                            line_idx = min(max(current_zone_idx - 1, 0), len(zone_centers) - 1)
                            line_pt = np.asarray(zone_centers[line_idx], dtype=np.float32)
                            vel = np.asarray(sim_state_velocity, dtype=np.float32)
                            vel_norm = float(np.linalg.norm(vel)) or 1.0
                            dot_h = float(np.dot(vel / vel_norm, axis_vec))
                            heading_err_deg = float(np.degrees(np.arccos(max(min(dot_h, 1.0), -1.0))))
                            lat_vel = float(np.dot(vel, right))
                            bonus = -0.04 * min(30.0, heading_err_deg) - 0.08 * min(15.0, abs(lat_vel))
                            rollout_results["takeoff_heading_err_deg"] = round(heading_err_deg, 2)
                            rollout_results["takeoff_lat_vel_ms"] = round(lat_vel, 2)
                            rollout_results["takeoff_bonus"] = round(bonus, 4)
                            rollout_results["takeoff_idx"] = (
                                len(rollout_results["actions"]) - 1 if rollout_results["actions"] else None
                            )
                    self._prev_grounded = grounded_now
                    rollout_results["current_zone_idx"].append(current_zone_idx)

                    meters_in_current_zone = np.clip(
                        (sim_state_position - zone_transitions[current_zone_idx - 1]).dot(
                            normalized_vector_along_track_axis[current_zone_idx - 1]
                        ),
                        0,
                        distance_between_zone_transitions[current_zone_idx - 1],
                    )

                    distance_since_track_begin = (
                        distance_from_start_track_to_prev_zone_transition[current_zone_idx - 1] + meters_in_current_zone
                    )

                    # ==== Construct features
                    state_zone_center_coordinates_in_car_reference_system = sim_state_orientation.dot(
                        (
                            zone_centers[
                                current_zone_idx : current_zone_idx
                                + config_copy.one_every_n_zone_centers_in_inputs
                                * config_copy.n_zone_centers_in_inputs : config_copy.one_every_n_zone_centers_in_inputs,
                                :,
                            ]
                            - sim_state_position
                        ).T
                    ).T  # (n_zone_centers_in_inputs, 3)
                    state_y_map_vector_in_car_reference_system = sim_state_orientation.dot(np.array([0, 1, 0]))
                    state_car_velocity_in_car_reference_system = sim_state_orientation.dot(sim_state_velocity)
                    state_car_angular_velocity_in_car_reference_system = sim_state_orientation.dot(sim_state_angular_speed)

                    previous_actions = [
                        config_copy.inputs[rollout_results["actions"][k] if k >= 0 else config_copy.action_forward_idx]
                        for k in range(
                            len(rollout_results["actions"]) - config_copy.n_prev_actions_in_inputs, len(rollout_results["actions"])
                        )
                    ]

                    floats = np.hstack(
                        (
                            0,
                            np.array(
                                [
                                    previous_action[input_str]
                                    for previous_action in previous_actions
                                    for input_str in ["accelerate", "brake", "left", "right"]
                                ]
                            ),  # NEW
                            sim_state_car_gear_and_wheels.ravel(),  # NEW
                            state_car_angular_velocity_in_car_reference_system.ravel(),  # NEW
                            state_car_velocity_in_car_reference_system.ravel(),
                            state_y_map_vector_in_car_reference_system.ravel(),
                            state_zone_center_coordinates_in_car_reference_system.ravel(),
                            min(
                                config_copy.margin_to_announce_finish_meters,
                                distance_from_start_track_to_prev_zone_transition[
                                    len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map
                                ]
                                - distance_since_track_begin,
                            ),
                            sim_state_mobil.is_freewheeling,
                        )
                    ).astype(np.float32)

                    pc5 = time.perf_counter_ns()
                    instrumentation__grab_floats += pc5 - pc2

                    compute_action_asap_floats = False

                if self.pending_first_msgtype is not None:
                    msgtype = self.pending_first_msgtype
                    self.pending_first_msgtype = None
                else:
                    msgtype = self.iface._read_int32()

                # =============================================
                #        READ INCOMING MESSAGES
                # =============================================
                if msgtype == int(MessageType.SC_RUN_STEP_SYNC):
                    _time = self.iface._read_int32()

                    if _time > 0 and this_rollout_has_seen_t_negative:
                        if _time % 50 == 0:
                            instrumentation__between_run_steps += time.perf_counter_ns() - pc
                    pc = time.perf_counter_ns()

                    # ============================
                    # BEGIN ON RUN STEP
                    # ============================

                    if not self.timeout_has_been_set:
                        self.iface.set_timeout(config_copy.timeout_during_run_ms)
                        self.iface.execute_command(f"cam {config_copy.game_camera_number}")
                        self.timeout_has_been_set = True

                    if not self.UI_disabled and _time < map_change_requested_time:
                        self.iface.toggle_interface(False)
                        self.UI_disabled = True

                    if _time == 0 and (map_path not in self.start_states):
                        self.start_states[map_path] = self.iface.get_simulation_state()

                    if (not give_up_signal_has_been_sent) and (map_path != self.latest_map_path_requested):
                        self.request_map(map_path, zone_centers)

                        map_change_requested_time = _time
                        give_up_signal_has_been_sent = True
                    elif (not give_up_signal_has_been_sent) and (map_path not in self.start_states):
                        self.iface.give_up()
                        give_up_signal_has_been_sent = True
                    elif not give_up_signal_has_been_sent:
                        start_state = self.chosen_start_state
                        if start_state is None:
                            start_state = self.start_states[map_path]
                        self.iface.rewind_to_state(start_state)
                        _time = 0
                        give_up_signal_has_been_sent = True
                        this_rollout_has_seen_t_negative = True
                        last_progress_improvement_ms = int(getattr(start_state, "race_time", 0))
                    elif (
                        (
                            _time > self.max_overall_duration_ms
                            or _time
                            > last_progress_improvement_ms
                            + self._no_vcp_cutoff_ms(current_zone_idx, finish_zone_idx)
                        )
                        and this_rollout_has_seen_t_negative
                        and not this_rollout_is_finished
                    ):
                        # FAILED TO FINISH IN TIME
                        simulation_state = self.iface.get_simulation_state()
                        race_time = max([simulation_state.race_time, 1e-12])  # Epsilon trick to avoid division by zero

                        end_race_stats["race_finished"] = False
                        end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
                        end_race_stats["race_time_for_ratio"] = race_time
                        end_race_stats["instrumentation__answer_normal_step"] = instrumentation__answer_normal_step / race_time * 50
                        end_race_stats["instrumentation__answer_action_step"] = instrumentation__answer_action_step / race_time * 50
                        end_race_stats["instrumentation__between_run_steps"] = instrumentation__between_run_steps / race_time * 50
                        end_race_stats["instrumentation__grab_frame"] = instrumentation__grab_frame / race_time * 50
                        end_race_stats["instrumentation__convert_frame"] = instrumentation__convert_frame / race_time * 50
                        end_race_stats["instrumentation__grab_floats"] = instrumentation__grab_floats / race_time * 50
                        end_race_stats["instrumentation__exploration_policy"] = instrumentation__exploration_policy / race_time * 50
                        end_race_stats["instrumentation__request_inputs_and_speed"] = (
                            instrumentation__request_inputs_and_speed / race_time * 50
                        )
                        end_race_stats["tmi_protection_cutoff"] = False
                        end_race_stats["end_reason"] = (
                            "overall_cutoff" if _time > self.max_overall_duration_ms else "no_vcp_cutoff"
                        )

                        self.iface.rewind_to_current_state()

                        self.msgtype_response_to_wakeup_TMI = msgtype
                        self.iface.set_timeout(config_copy.timeout_between_runs_ms)
                        if frame_expected:
                            self.iface.unrequest_frame()
                            frame_expected = False
                        this_rollout_is_finished = True
                    elif (
                        self._off_track_detected(
                            self.iface.get_simulation_state(),
                            current_zone_idx,
                            zone_centers,
                            normalized_vector_along_track_axis,
                        )
                        and this_rollout_has_seen_t_negative
                        and not this_rollout_is_finished
                    ):
                        # The car has left the road corridor: fail the rollout like a cutoff.
                        simulation_state = self.iface.get_simulation_state()
                        race_time = max([simulation_state.race_time, 1e-12])  # Epsilon trick to avoid division by zero
                        end_race_stats["race_finished"] = False
                        end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
                        end_race_stats["race_time_for_ratio"] = race_time
                        end_race_stats["instrumentation__answer_normal_step"] = instrumentation__answer_normal_step / race_time * 50
                        end_race_stats["instrumentation__answer_action_step"] = instrumentation__answer_action_step / race_time * 50
                        end_race_stats["instrumentation__between_run_steps"] = instrumentation__between_run_steps / race_time * 50
                        end_race_stats["instrumentation__grab_frame"] = instrumentation__grab_frame / race_time * 50
                        end_race_stats["instrumentation__convert_frame"] = instrumentation__convert_frame / race_time * 50
                        end_race_stats["instrumentation__grab_floats"] = instrumentation__grab_floats / race_time * 50
                        end_race_stats["instrumentation__exploration_policy"] = instrumentation__exploration_policy / race_time * 50
                        end_race_stats["instrumentation__request_inputs_and_speed"] = (
                            instrumentation__request_inputs_and_speed / race_time * 50
                        )
                        end_race_stats["tmi_protection_cutoff"] = False
                        end_race_stats["end_reason"] = "off_track"
                        rollout_results["off_track"] = True
                        print("Rollout terminated: off track", flush=True)

                        self.iface.rewind_to_current_state()

                        self.msgtype_response_to_wakeup_TMI = msgtype
                        self.iface.set_timeout(config_copy.timeout_between_runs_ms)
                        if frame_expected:
                            self.iface.unrequest_frame()
                            frame_expected = False
                        this_rollout_is_finished = True

                    if not this_rollout_is_finished:
                        this_rollout_has_seen_t_negative |= _time < 0

                        if _time >= 0 and _time % (10 * self.run_steps_per_action) == 0 and this_rollout_has_seen_t_negative:
                            last_known_simulation_state = self.iface.get_simulation_state()
                            self.iface.rewind_to_current_state()
                            self.request_speed(0)
                            compute_action_asap = True  # not self.iface.race_finished() #Paranoid check that the race is not finished, which I think could happen because on_step comes before on_cp_count
                            if compute_action_asap:
                                compute_action_asap_floats = True
                                frame_expected = True
                                self.iface.request_frame(config_copy.W_downsized, config_copy.H_downsized)

                            if _time % (10 * self.run_steps_per_action * config_copy.update_inference_network_every_n_actions) == 0:
                                update_network()

                    # ============================
                    # END ON RUN STEP
                    # ============================
                    if self.msgtype_response_to_wakeup_TMI is None:
                        self.iface._respond_to_call(msgtype)

                    if _time > 0 and this_rollout_has_seen_t_negative:
                        if _time % 40 == 0:
                            instrumentation__answer_normal_step += time.perf_counter_ns() - pc
                            pc = time.perf_counter_ns()
                        elif _time % 50 == 0:
                            instrumentation__answer_action_step += time.perf_counter_ns() - pc
                            pc = time.perf_counter_ns()
                elif msgtype == int(MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC):
                    current = self.iface._read_int32()
                    target = self.iface._read_int32()

                    simulation_state = self.iface.get_simulation_state()
                    end_race_stats["cp_time_ms"].append(simulation_state.race_time)
                    # ============================
                    # BEGIN ON CP COUNT
                    # ============================

                    if current == target:  # Finished the race !!
                        cp_times_bug_handling_attempts = 0
                        while len(simulation_state.cp_data.cp_times) == 0 and cp_times_bug_handling_attempts < 5:
                            cp_times_bug_handling_attempts += 1
                        if len(simulation_state.cp_data.cp_times) != 0:
                            simulation_state.cp_data.cp_times[-1].time = -1  # Equivalent to prevent_simulation_finish()
                            self.iface.rewind_to_state(simulation_state)
                        else:
                            self.iface.prevent_simulation_finish()

                        if (
                            this_rollout_has_seen_t_negative and not this_rollout_is_finished
                        ):  # We shouldn't take into account a race finished after we ended the rollout
                            if (
                                len(rollout_results["current_zone_idx"]) == len(rollout_results["frames"]) + 1
                            ):  # Handle the case where the floats have been computed but the race ended so we don't actually compute an action
                                rollout_results["current_zone_idx"].pop(-1)

                            end_race_stats["race_finished"] = True
                            end_race_stats["race_time"] = simulation_state.race_time
                            rollout_results["race_time"] = simulation_state.race_time
                            end_race_stats["race_time_for_ratio"] = simulation_state.race_time
                            end_race_stats["instrumentation__answer_normal_step"] = (
                                instrumentation__answer_normal_step / simulation_state.race_time * 50
                            )
                            end_race_stats["instrumentation__answer_action_step"] = (
                                instrumentation__answer_action_step / simulation_state.race_time * 50
                            )
                            end_race_stats["instrumentation__between_run_steps"] = (
                                instrumentation__between_run_steps / simulation_state.race_time * 50
                            )
                            end_race_stats["instrumentation__grab_frame"] = instrumentation__grab_frame / simulation_state.race_time * 50
                            end_race_stats["instrumentation__convert_frame"] = (
                                instrumentation__convert_frame / simulation_state.race_time * 50
                            )
                            end_race_stats["instrumentation__grab_floats"] = instrumentation__grab_floats / simulation_state.race_time * 50
                            end_race_stats["instrumentation__exploration_policy"] = (
                                instrumentation__exploration_policy / simulation_state.race_time * 50
                            )
                            end_race_stats["instrumentation__request_inputs_and_speed"] = (
                                instrumentation__request_inputs_and_speed / simulation_state.race_time * 50
                            )
                            end_race_stats["tmi_protection_cutoff"] = False
                            end_race_stats["end_reason"] = "finished"

                            this_rollout_is_finished = True  # SUCCESSFULLY FINISHED THE RACE
                            self.msgtype_response_to_wakeup_TMI = msgtype
                            self.iface.set_timeout(config_copy.timeout_between_runs_ms)
                            if frame_expected:
                                self.iface.unrequest_frame()
                                frame_expected = False

                            rollout_results["current_zone_idx"].append(finish_zone_idx)
                            rollout_results["frames"].append(np.nan)
                            rollout_results["input_w"].append(np.nan)
                            rollout_results["actions"].append(np.nan)
                            rollout_results["action_was_greedy"].append(np.nan)
                            rollout_results["action_was_assisted"].append(False)
                            rollout_results["car_gear_and_wheels"].append(np.nan)
                            # Credit the distance actually driven to the finish
                            # arch. Using the end of the polyline credited 241 m
                            # of phantom progress, which was +2.41 of reward on
                            # top of the finish bonus.
                            rollout_results["meters_advanced_along_centerline"].append(
                                distance_from_start_track_to_prev_zone_transition[finish_zone_idx]
                            )

                    # ============================
                    # END ON CP COUNT
                    # ============================
                    if self.msgtype_response_to_wakeup_TMI is None:
                        self.iface._respond_to_call(msgtype)
                elif msgtype == int(MessageType.SC_LAP_COUNT_CHANGED_SYNC):
                    self.iface._read_int32()
                    self.iface._read_int32()
                    self.iface._respond_to_call(msgtype)
                elif msgtype == int(MessageType.SC_REQUESTED_FRAME_SYNC):
                    frame = self.grab_screen()
                    frame_expected = False
                    if (
                        give_up_signal_has_been_sent
                        and this_rollout_has_seen_t_negative
                        and not this_rollout_is_finished
                        and compute_action_asap
                    ):
                        pc6 = time.perf_counter_ns()
                        instrumentation__grab_frame += pc6 - pc5
                        assert self.latest_tm_engine_speed_requested == 0
                        assert not compute_action_asap_floats
                        frame = np.expand_dims(cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY), 0)
                        # frame is a numpy array of shape (1, H, W) and dtype np.uint8
                        rollout_results["frames"].append(frame)
                        pc7 = time.perf_counter_ns()
                        instrumentation__convert_frame += pc7 - pc6

                        (
                            action_idx,
                            action_was_greedy,
                            q_value,
                            q_values,
                        ) = exploration_policy(rollout_results["frames"][-1], floats)

                        pc8 = time.perf_counter_ns()
                        instrumentation__exploration_policy += pc8 - pc7

                        # A freshly rewound car at zero speed reverses if the
                        # policy picks a brake action (6 to 11 all hold brake).
                        # Keep the policy's steering, force accelerate, and
                        # record the action that was actually played so the
                        # buffer target matches the game.
                        effective_action = assisted_action(
                            action_idx,
                            float(floats[58]),
                            n_th_action_we_compute,
                            enabled=config_copy.launch_assist_enabled,
                            max_actions=config_copy.launch_assist_max_actions,
                            min_forward_speed=config_copy.launch_assist_min_forward_speed_m_per_s,
                        )
                        action_was_assisted = effective_action != action_idx

                        self.request_inputs(effective_action, rollout_results)
                        self.request_speed(self.running_speed)

                        if n_th_action_we_compute == 0:
                            end_race_stats["value_starting_frame"] = q_value
                            for i, val in enumerate(np.nditer(q_values)):
                                end_race_stats[f"q_value_{i}_starting_frame"] = val
                        rollout_results["meters_advanced_along_centerline"].append(distance_since_track_begin)
                        rollout_results["input_w"].append(config_copy.inputs[effective_action]["accelerate"])
                        rollout_results["actions"].append(effective_action)
                        # An assisted action is a behavior intervention, not the
                        # greedy action, so the n-step window must stop here.
                        rollout_results["action_was_greedy"].append(action_was_greedy and not action_was_assisted)
                        # The buffer skips these transitions: the substituted
                        # action is not the policy's choice, so training on it
                        # teaches the policy to drive on actions it did not pick.
                        rollout_results["action_was_assisted"].append(bool(action_was_assisted))
                        rollout_results["car_gear_and_wheels"].append(sim_state_car_gear_and_wheels)
                        rollout_results["q_values"].append(q_values)
                        rollout_results["state_float"].append(floats)

                        compute_action_asap = False
                        n_th_action_we_compute += 1

                        if self.telemetry_path is not None:
                            self._telemetry_record_action(
                                current_zone_idx,
                                sim_state_position,
                                sim_state_velocity,
                                sim_state_car_gear_and_wheels,
                                effective_action,
                                action_was_assisted,
                                zone_centers,
                                normalized_vector_along_track_axis,
                                float(last_known_simulation_state.race_time),
                                sim_state_angular_speed,
                                sim_state_orientation,
                            )

                        if not self.game_activated:
                            if self.tm_window_id is not None:
                                ensure_not_minimized(self.tm_window_id)
                            _set_window_focus(self.tm_window_id)
                            self.game_activated = True
                            if config_copy.is_linux:
                                # With the switch to ModLoader, we observed that the game instance needs to be focused once to work properly,
                                # but this needs to be done late enough AND not when another game instance is starting.
                                self.game_spawning_lock.release()

                        instrumentation__request_inputs_and_speed += time.perf_counter_ns() - pc8
                    self.iface._respond_to_call(msgtype)
                elif msgtype == int(MessageType.C_SHUTDOWN):
                    self.iface.close()
                elif msgtype == int(MessageType.SC_ON_CONNECT_SYNC):
                    if self.latest_map_path_requested == -1:  # Game was relaunched and must have console open
                        self.iface.execute_command("toggle_console")
                    if self.tm_window_id is not None:
                        ensure_not_minimized(self.tm_window_id)
                    self.request_speed(1)
                    self.iface.set_on_step_period(self.run_steps_per_action * 10)
                    self.iface.execute_command(f"set countdown_speed {self.running_speed}")
                    self.iface.execute_command(f"set autologin {config_copy.username}")
                    self.iface.execute_command("set unfocused_fps_limit false")
                    self.iface.execute_command("set skip_map_load_screens true")
                    self.iface.execute_command("set disable_forced_camera true")
                    self.iface.execute_command("set autorewind false")
                    self.iface.execute_command("set auto_reload_plugins false")
                    # A freshly attached or relaunched game may still be playing its intro
                    # video when it connects, and asking it whether it is in the menus can
                    # block for a long time in that state. The map command is safe to issue
                    # right away: a collector always starts a fresh rollout on connect, and a
                    # game without the right map could never send a run step to retry from.
                    if map_path != self.latest_map_path_requested:
                        print("Requested map load")
                        self.request_map(map_path, zone_centers)
                    if not self.startup_barrier_passed:
                        # Pause this freshly loaded game so the next instance can start
                        # without competing for the GPU, then wait for the whole fleet.
                        self.startup_barrier_passed = True
                        self.iface.set_speed(0)
                        self.release_spawn_lock()
                        self._wait_for_startup_barrier()
                        self.request_speed(1)
                    else:
                        self.release_spawn_lock()
                    self.iface._respond_to_call(msgtype)
                else:
                    pass
        except socket.timeout as err:
            print("Cutoff rollout due to TMI timeout", err)
            self.iface.close()
            end_race_stats["tmi_protection_cutoff"] = True
            end_race_stats["end_reason"] = "tmi_protection_cutoff"
            self.last_rollout_crashed = True
            ensure_not_minimized(self.tm_window_id)

        if self.telemetry_path is not None:
            self._telemetry_flush(end_race_stats, rollout_results, zone_centers)
        return rollout_results, end_race_stats

    # ------------------------------------------------------------------
    # Read-only diagnostic telemetry. Not used by training.
    # ------------------------------------------------------------------
    _FINISH_BLOCK_CENTER = np.array([368.0, 168.0, 304.0], dtype=np.float32)

    def _no_vcp_cutoff_ms(self, current_zone_idx, finish_zone_idx):
        final_cutoff = getattr(config_copy, "final_zone_no_vcp_cutoff_ms", 5000)
        if finish_zone_idx is not None and current_zone_idx is not None:
            if int(current_zone_idx) >= int(finish_zone_idx) - 200:
                return final_cutoff
        return self.max_minirace_duration_ms

    def _off_track_detected(self, simulation_state, zone_idx, zone_centers, normalized_vector_along_track_axis):
        # Final-straight-only rule. Earlier track is left alone so throughput
        # there is unaffected. Applies only to zones >= final_straight_min_zone.
        if not getattr(config_copy, "final_straight_off_platform_enabled", False):
            return False
        if zone_idx is None:
            return False
        if int(zone_idx) < int(getattr(config_copy, "final_straight_min_zone", 5450)):
            return False

        dyna = simulation_state.dyna.current_state
        position = np.asarray(dyna.position, dtype=np.float32)
        wheels = simulation_state.simulation_wheels
        grounded = int(sum(1 for i in range(4) if wheels[i].real_time_state.has_ground_contact))

        if grounded > 0:
            self._airborne_streak_ms = 0
        else:
            self._airborne_streak_ms += 50

        idx = min(max(int(zone_idx) - 1, 0), len(zone_centers) - 1)
        line_pt = np.asarray(zone_centers[idx], dtype=np.float32)
        height_delta = float(position[1] - line_pt[1])

        platform_half = float(getattr(config_copy, "final_straight_platform_half_width_m", 18.0))
        below_line = float(getattr(config_copy, "final_straight_below_line_m", 0.0))
        cutoff_ms = int(getattr(config_copy, "final_straight_all_wheels_off_cutoff_ms", 1000))

        x_center = float(getattr(config_copy, "final_straight_platform_x_center", 368.0))
        if utilities.outside_racing_corridor(
            position_x=float(position[0]),
            line_x=float(line_pt[0]),
            center_x=x_center,
            half_width=platform_half,
            follows_line=bool(getattr(config_copy, "final_straight_corridor_follows_line", False)),
            right_margin=getattr(config_copy, "final_straight_corridor_right_margin_m", None),
        ):
            return True
        if grounded == 0 and self._airborne_streak_ms >= cutoff_ms and height_delta < below_line:
            return True
        return False

    def _line_right_vector(self, axis_vec):
        fx, fy, fz = float(axis_vec[0]), float(axis_vec[1]), float(axis_vec[2])
        right = np.array([fz, 0.0, -fx], dtype=np.float32)
        norm = float(np.linalg.norm(right))
        if norm < 1e-6:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        return right / norm

    def _telemetry_record_action(
        self,
        current_zone_idx,
        sim_state_position,
        sim_state_velocity,
        sim_state_car_gear_and_wheels,
        effective_action,
        action_was_assisted,
        zone_centers,
        normalized_vector_along_track_axis,
        race_time_ms,
        angular_speed=None,
        angular_orientation=None,
    ):
        try:
            pos = np.asarray(sim_state_position, dtype=np.float32)
            vel = np.asarray(sim_state_velocity, dtype=np.float32)
            zone_idx = int(current_zone_idx)
            line_idx = min(max(zone_idx - 1, 0), len(zone_centers) - 1)
            line_pt = np.asarray(zone_centers[line_idx], dtype=np.float32)
            axis = normalized_vector_along_track_axis[min(max(line_idx - 1, 0), len(normalized_vector_along_track_axis) - 1)]
            right = self._line_right_vector(axis)
            offset = float(np.dot(pos - line_pt, right))
            height_delta = float(pos[1] - line_pt[1])
            speed = float(np.linalg.norm(vel))

            wheels_grounded = int(
                np.sum(np.asarray(sim_state_car_gear_and_wheels[4:8], dtype=np.float32) > 0.5)
            )
            turbo = bool(
                any(float(sim_state_car_gear_and_wheels[16 + w * 4 + 3]) > 0.5 for w in range(4))
            )
            row = {
                "t_ms": race_time_ms,
                "idx": len(self._telemetry_rows),
                "zone": zone_idx,
                "pos": [round(float(v), 3) for v in pos],
                "speed": round(speed, 3),
                "lat_offset_m": round(offset, 3),
                "height_delta_m": round(height_delta, 3),
                "wheels_grounded": wheels_grounded,
                "turbo": turbo,
                "action": int(effective_action),
                "assisted": bool(action_was_assisted),
            }
            # Step 3 extra telemetry on the final-straight approach window
            if 5400 <= zone_idx <= 5620 or 4780 <= zone_idx <= 5130:
                vel = np.asarray(sim_state_velocity, dtype=np.float32)
                vel_norm = float(np.linalg.norm(vel))
                if vel_norm > 1e-3:
                    vel_dir = vel / vel_norm
                    flat_vel = np.array([vel[0], 0.0, vel[2]], dtype=np.float32)
                    signed_lat_vel = float(np.dot(vel, right))
                    dot = float(np.dot(vel_dir, np.asarray(axis, dtype=np.float32)))
                    dot = max(min(dot, 1.0), -1.0)
                    heading_err_deg = float(np.degrees(np.arccos(dot)))
                    row["lat_vel_ms"] = round(signed_lat_vel, 3)
                    row["heading_err_deg"] = round(heading_err_deg, 2)
                else:
                    row["lat_vel_ms"] = 0.0
                    row["heading_err_deg"] = 0.0
                if angular_speed is not None:
                    ang = np.asarray(angular_speed, dtype=np.float32)
                    if angular_orientation is not None:
                        ang = np.asarray(angular_orientation, dtype=np.float32).dot(ang)
                    row["yaw_rate_deg_s"] = round(float(np.degrees(ang[1])), 3)
                else:
                    row["yaw_rate_deg_s"] = 0.0
            self._telemetry_rows.append(row)
        except Exception as telemetry_error:
            print("telemetry row skipped:", telemetry_error)

    def _telemetry_flush(self, end_race_stats, rollout_results, zone_centers):
        rows = self._telemetry_rows
        rows_len = len(rows)
        last_real_zone = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
        first_zone = rows[0]["zone"] if rows else None
        max_zone = max(r["zone"] for r in rows) if rows else None
        self._telemetry_seq += 1
        trigger_t = None
        for r in rows:
            if r["zone"] >= last_real_zone:
                trigger_t = r["t_ms"]
                break
        final_pos = rows[-1]["pos"] if rows else None
        final_speed = rows[-1]["speed"] if rows else None
        turbo_frames = sum(1 for r in rows if r["turbo"])
        max_abs_offset = max((abs(r["lat_offset_m"]) for r in rows), default=0.0)
        min_height = min((r["height_delta_m"] for r in rows), default=0.0)
        end_reason = end_race_stats.get("end_reason") or (
            "finished" if end_race_stats.get("race_finished") else "unknown"
        )
        end_t = (
            end_race_stats.get("race_time")
            if end_race_stats.get("race_finished")
            else end_race_stats.get("race_time_for_ratio")
        )
        try:
            seconds_from_last_zone = (float(end_t) - float(trigger_t)) / 1000.0 if (end_t is not None and trigger_t is not None) else None
        except Exception:
            seconds_from_last_zone = None
        finish_delta = None
        finish_height_delta = None
        finish_z_delta = None
        if final_pos is not None:
            diff = np.asarray(final_pos, dtype=np.float32) - self._FINISH_BLOCK_CENTER
            finish_delta = round(float(np.linalg.norm(diff)), 3)
            finish_height_delta = round(float(final_pos[1] - self._FINISH_BLOCK_CENTER[1]), 3)
            finish_z_delta = round(float(final_pos[2] - self._FINISH_BLOCK_CENTER[2]), 3)
        summary = {
            "rollout_idx": self._telemetry_seq,
            "end_reason": end_reason,
            "n_action_rows": rows_len,
            "first_zone": first_zone,
            "furthest_zone": max_zone,
            "furthest_distance_from_start_m": (max_zone - config_copy.n_zone_centers_extrapolate_before_start_of_map) * 0.5 if max_zone is not None else None,
            "touched_turbo": turbo_frames > 0,
            "turbo_frames": turbo_frames,
            "max_abs_lat_offset_m": round(max_abs_offset, 3),
            "min_height_delta_m": round(min_height, 3),
            "final_speed_ms": round(final_speed, 3) if final_speed is not None else None,
            "final_pos": final_pos,
            "dist_to_finish_center_m": finish_delta,
            "height_delta_to_finish_m": finish_height_delta,
            "z_delta_to_finish_m": finish_z_delta,
            "seconds_from_last_zone_to_end_s": (
                round(seconds_from_last_zone, 3) if seconds_from_last_zone is not None else None
            ),
        }
        payload = {"summary": summary, "rows": rows}
        try:
            with open(self.telemetry_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        except OSError as telemetry_error:
            print("telemetry flush failed:", telemetry_error)
        self._telemetry_rows = []
