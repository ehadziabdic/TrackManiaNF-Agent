"""
This file contains a run's configuration.
It is expected that this file contains all relevant information about a run.

Two files named "config.py" and "config_copy.py" coexist in the same folder.

At the beginning of training, parameters are copied from config.py to config_copy.py
During training, config_copy.py will be reloaded at regular time intervals.
config_copy.py is NOT tracked in git, as it is essentially a temporary file.

Training parameters modifications made during training in config_copy.py will be applied on the fly
without losing the existing content of the replay buffer.

The content of config.py may be modified after starting a run: it will have no effect on the ongoing run.
This setup provides the possibility to:
1) Modify training parameters on the fly
2) Continue to code, use git, and modify config.py without impacting an ongoing run.

This file is preconfigured with sensible hyperparameters for the map ESL-Hockolicious, assuming the user
has a computer with 16GB RAM.
"""
from itertools import repeat

from config_files.inputs_list import *
from config_files.state_normalization import *
from config_files.user_config import *

W_downsized = 160
H_downsized = 120

run_name = "a13_iqn_v5"
# 2026-11-14: the finetune lineage. The route is the normal A13 route, not the
# WR shortcut, and the reference is the better ghost supplied by the user
# (author-medal pace), built into maps/A13-Race_0.5m_cl_v5.npy. The recipe
# copies the WR run the user liked: from scratch, 500,000 memories, first-action
# perturbation 1.0 and the launch assist. The WR run lives in save/a13_iqn_wr;
# v1, v2 and v4 are untouched, and v2 stays the baseline record (32.330 s).
# The line exists and passed every installer gate (finish zone 5,872, ghost
# distance mean 0.15 m). It follows the ghost's x and z at every ext5 zone and
# keeps ext5's height, so the ext5 zone constants below still apply.
# Keep this file dormant until the WR v2 lineage has been assessed.
running_speed = 100

tm_engine_step_per_action = 5
ms_per_tm_engine_step = 10
ms_per_action = ms_per_tm_engine_step * tm_engine_step_per_action
n_zone_centers_in_inputs = 40
one_every_n_zone_centers_in_inputs = 20
n_zone_centers_extrapolate_after_end_of_map = 1000
n_zone_centers_extrapolate_before_start_of_map = 20
n_prev_actions_in_inputs = 5
n_contact_material_physics_behavior_types = 4  # See contact_materials.py
cutoff_rollout_if_race_not_finished_within_duration_ms = 120_000
# 2026-11-12 (Phase E): the no-VCP watchdog waited 2 s and then ended the
# rollout with NO terminal penalty, so ending the rollout was worth more than
# finishing it. The numbers with the old value: a lap of 40 s over 2930 m nets
# 0.01*2930 - 0.0012*40000 + 3.0 = -15.7, a rollout that died at zone 5453
# after 33.9 s nets -13.5, and a rollout that stalled at zone 280 after 4 s
# nets -3.5. The learner was right to prefer dying: both collapses did exactly
# that (8 of 14 no-VCP cutoffs at zone 280 on 2026-11-11, the deaths at zone
# 5453 on 2026-11-12). The watchdog now waits long enough that the cheapest
# failure is worth less than a clean lap: 15 s of waiting costs more time than
# the whole lap saves.
cutoff_rollout_if_no_vcp_passed_within_duration_ms = 15_000

temporal_mini_race_duration_ms = 7000
temporal_mini_race_duration_actions = temporal_mini_race_duration_ms // ms_per_action
oversample_long_term_steps = 40
oversample_maximum_term_steps = 5
min_horizon_to_update_priority_actions = temporal_mini_race_duration_actions - 40
# If mini_race_time == mini_race_duration this is the end of the minirace
margin_to_announce_finish_meters = 700

global_schedule_speed = 0.5

epsilon_schedule = [
    (0, 1),
    (50_000, 1),
    (300_000, 0.1),
    # 2026-11-09: the policy learned to hold brake at the start line while the
    # curriculum kept it busy further up the track. Re-open exploration after the
    # AMP freeze was fixed, then decay again over the next 550k memories.
    (1_300_000, 0.45),
    # 2026-11-09: the curriculum was rebuilt as a full-track ladder and the
    # launch assist was added, so exploration is re-opened once more and decays
    # over the next million memories instead of collapsing at 1.85M.
    (1_650_000, 0.30),
    (2_650_000, 0.05),
    (3_500_000, 0.03),
    # 2026-11-11: re-open exploration after the finish/off-track refactor, so the
    # policy can rediscover boost entries under the new reward scale.
    (8_500_000, 0.12),
    (10_000_000, 0.06),
    (12_000_000, 0.03),
]
epsilon_boltzmann_schedule = [
    (0, 0.15),
    (1_500_000, 0.03),
    (8_500_000, 0.10),
    (10_000_000, 0.05),
    (12_000_000, 0.03),
]
tau_epsilon_boltzmann = 0.01
discard_non_greedy_actions_in_nsteps = True
buffer_test_ratio = 0.05

# ==== First-action perturbation ==============================================
# TrackMania is deterministic: a greedy policy replays the same input sequence
# from the same state forever, so it cannot discover that a different first
# action leads somewhere better. The Linesight author hit exactly this on A12
# and solved it by randomising the first action of every attempt, keeping the
# policy greedy for the rest of the run. 0.0 is off and keeps the pre-2026-11-12
# behaviour; 1.0 perturbs every attempt.
# Evidence: docs/references/A12_video_notes.md (06:03 to 06:43).
first_action_perturbation_probability = 1.0

engineered_speedslide_reward_schedule = [
    (0, 0),
]
engineered_neoslide_reward_schedule = [
    (0, 0),
]
engineered_kamikaze_reward_schedule = [
    (0, 0),
]
engineered_close_to_vcp_reward_schedule = [
    (0, 0),
]
# 2026-11-11 Step 5: disabled for the validation run so the
# finish/off-track metrics attribute cleanly to Steps 1-4.
# 2026-11-11 19:20 (Phase A): the tax is now windowed. A blanket tax would
# punish the reference lap, which flips 41 to 50 percent of its steer pairs in
# the boost and final sections. In the diagonal and the tube it flips 5.6 and
# 0.0 percent, while the policy flips 34.6 and 39.7 percent, so the window
# belongs there. The value stays 0.0 (the tax is off) until Phase B turns it
# on, and the window is only read when it is on.
engineered_steering_flip_reward_schedule = [
    (0, 0.0),
]
engineered_steering_flip_reward_zone_lo = None
engineered_steering_flip_reward_zone_hi = None
# Explicit bonus for staying planted (all wheels down, low lateral speed, low
# yaw rate) inside the seeded boost span. Rewards a stable entry and exit of
# the turbo pads, where crashing is the common failure mode.
engineered_boost_stability_reward_schedule = [
    (0, 0.0),
]

n_steps = 3
constant_reward_per_ms = -6 / 5000
reward_per_m_advanced_along_centerline = 5 / 500

float_input_dim = 27 + 3 * n_zone_centers_in_inputs + 4 * n_prev_actions_in_inputs + 4 * n_contact_material_physics_behavior_types + 1
float_hidden_dim = 256
conv_head_output_dim = 5632
dense_hidden_dimension = 512
iqn_embedding_dimension = 64
iqn_n = 8  # must be an even number because we sample tau symmetrically around 0.5
iqn_k = 32  # must be an even number because we sample tau symmetrically around 0.5
iqn_kappa = 5e-3
use_ddqn = True

prio_alpha = np.float32(0.2)  # Rainbow-IQN paper: 0.2, Rainbow paper: 0.5, PER paper 0.6
prio_epsilon = np.float32(2e-3)  # Defaults to 10^-6 in stable-baselines
prio_beta = np.float32(1)

# 2026-11-27 replay-reuse fix. With N=32 and the 4x batch-size accounting in
# learner_process.py:619-623, each stored transition gets ~24 real gradient
# samples once the 500k buffer is full. Erosion onset at 8.50M coincided with
# the buffer reaching 500k (the beta 4->1 switch). Cut N to 8: ~6 samples per
# generated frame instead of ~24, removing 75% of the optimization dose that
# coincided with three prior erosions. LR stays pinned at 3e-6. Everything
# else byte-identical to config_v5_stable.py. Set at launch only: the learner
# reloads config_copy.py mid-run and would desync offset if N changed live.
number_times_single_memory_is_used_before_discard = 8  # 8 // 4

memory_size_schedule = [
    (0, (50_000, 20_000)),
    (5_000_000 * global_schedule_speed, (100_000, 75_000)),
    (7_000_000 * global_schedule_speed, (500000, 250000)),
]
# 2026-11-12 Phase C: the warm-up threshold (150k of the 200k capacity) was
# left where it is on purpose. Raising it past 150k means raising the
# capacity too, because the learner waits for len(buffer) >= start_learn and
# the buffer can never hold more than its capacity. 300k transitions of
# 160x120x3 images is about 17 GB of RAM on a 32 GB machine that also runs
# the game, and the binding constraint is not how fresh the buffer is: it is
# that the value target moved under the policy when Phase A changed the
# finish zone. The learning rate ramp is what answers that, and a longer
# warm-up would only delay the same update by 17 minutes.
# 2026-11-20: v5 lateral-penalty resume collapse. The restored 8,131,347-frame
# value net (good snapshot save/_snapshots/a13_iqn_v5/20261120_043536) was refit
# at 1.5e-5 rising to 3.2e-5 after the graded lateral-penalty reward change,
# 15-30x the intended recovery rate. Finish rate fell 70% -> 8% in ~300k frames
# while loss/TD kept dropping: a clean value-target shock, not divergence.
# Pin LR to 1e-6 across the resume point and the 2-3h validation window, then
# ramp gently only while the policy holds. Same lesson as the 2026-11-12 Phase
# C note below, but that protective knot sat at 12.9M, the wrong frame for this
# 8.13M lineage.
# 2026-11-26 audit: restored the 19 Nov healthy schedule. The protective
# staircase at 7.5M had cut LR from 5e-5 to 1e-6, a 10x cut at the exact resume
# point, so the value net could never refit after the reward change.
# 2026-11-27 stable resume from the 33.9 s checkpoint (frame ~9.07M).
# Direct dose-response evidence from the two 26/27 Nov resumes:
#   Resume A: LR 1e-6..4.72e-6, stable, best lap 34.62 -> 33.92 s.
#   Resume B: LR 4.99e-6..1e-5, degraded (finish 0.318 -> 0.195, stalls
#             0.108 -> 0.386, action gap 0.173 -> 0.088, loss/TD falling).
# The 10M knot is not a discrete trigger; the sustained dose above ~7e-6 is.
# Cap LR at 3e-6 for the whole resume window (safe band < 4.72e-6), with no
# ramp back to 1e-5/5e-5. Everything else byte-identical to config.py.
lr_schedule = [
    (0, 1e-3),
    (3_000_000 * global_schedule_speed, 5e-5),
    (12_000_000 * global_schedule_speed, 5e-5),
    (7_000_000, 3e-6),
    (7_500_000, 3e-6),
    (9_000_000, 3e-6),
    (10_000_000, 3e-6),
    (11_000_000, 3e-6),
    (12_000_000, 3e-6),
    (12_900_000, 2e-6),
    (13_900_000, 2e-6),
    (15_500_000, 2e-6),
]
tensorboard_suffix_schedule = [
    (0, ""),
    (6_000_000 * global_schedule_speed, "_2"),
    (15_000_000 * global_schedule_speed, "_3"),
    (30_000_000 * global_schedule_speed, "_4"),
    (45_000_000 * global_schedule_speed, "_5"),
    (80_000_000 * global_schedule_speed, "_6"),
    (150_000_000 * global_schedule_speed, "_7"),
]
gamma_schedule = [
    (0, 0.999),
    (1_500_000, 0.999),
    (2_500_000, 1),
]

batch_size = 512
# 2026-11-09: the fp16 GradScaler collapsed to 7e-9 during the first v2 night.
# Scaled gradients overflowed fp16, every step was skipped, and the network
# trained on nothing for 7 hours while the log kept printing batch lines.
# fp32 measured faster than fp16 on this GTX 1660 Super (350 vs 579 ms for a
# 512x8 forward+backward), so both the risk and the speed argument are gone.
use_amp = False
weight_decay_lr_ratio = 1 / 50
adam_epsilon = 1e-4
adam_beta1 = 0.9
adam_beta2 = 0.999

single_reset_flag = 0
reset_every_n_frames_generated = 400_000_00000000
additional_transition_after_reset = 1_600_000
last_layer_reset_factor = 0.8  # 0 : full reset, 1 : nothing happens
overall_reset_mul_factor = 0.01  # 0 : nothing happens ; 1 : full reset

clip_grad_value = 1000
clip_grad_norm = 30

# 2026-11-12 Phase C: the gradient diagnostics. The learner now reports, for
# every batch, the gradient norm before clipping, the factor the norm clip
# applies, the share of coordinates that sit at the value clip, the norm of
# the advantage head and of the value head separately, and the size of the
# Bellman error. The collapse of 2026-11-11 was invisible in the loss, so
# these are the numbers that tell a collapse apart from a plateau.
gradient_telemetry_enabled = True

# 2026-11-12 Phase C: hold the advantage head still for this many batches, so
# the value head can adapt to the changed reward before the policy moves. It
# is a partial freeze: the shared trunk still takes the gradient of the value
# loss.
# 2026-11-20: armed at 5000 batches (~20 min) for the lateral-penalty resume so
# the value head re-fits to the new reward before the policy may move, paired
# with the 1e-6 recovery LR. Revert to 0 for normal lineages.
# 2026-11-26 audit: reverted to 0; freezing the advantage head after a
# reward change prevented the collapsed value net from refitting.
policy_head_freeze_batches = 0

# 2026-11-12 Phase C: the checkpoint snapshot rotator. The learner overwrites
# the same five files every five minutes, so a collapse used to destroy the
# state of the network from the minutes before it. The rotator keeps a rolling
# history under save/_snapshots/<run_name>/.
snapshot_interval_s = 900
snapshot_keep = 24

number_memories_trained_on_between_target_network_updates = 2048
soft_update_tau = 0.02

distance_between_checkpoints = 0.5
road_width = 90  ## a little bit of margin, could be closer to 24 probably ? Don't take risks there are curvy roads
max_allowable_distance_to_virtual_checkpoint = np.sqrt((distance_between_checkpoints / 2) ** 2 + (road_width / 2) ** 2)

timeout_during_run_ms = 10_100
timeout_between_runs_ms = 600_000_000
tmi_protection_timeout_s = 90  # a silent TMI socket means the in-game plugin died; 90 s max stall instead of 500 s
game_reboot_interval = 3600 * 12  # In seconds

frames_before_save_best_runs = 0

# ==== Curriculum start states =================================================
# Some rollouts start from a simulation state captured further along the track
# instead of always starting from the start line. Without this, a section the
# policy cannot clear is a wall it never sees past, and the value function never
# learns the rest of the map. States come from the agent's own rollouts, so the
# ladder extends itself as the furthest point reached moves forward.
curriculum_enabled = True
curriculum_state_spacing_m = 10  # capture a new state every 10 m of new progress
# 2026-11-09: 64 states was a 640 m ladder, so on a 2.9 km map the cap evicted
# the whole track and left only the finish.
# 2026-11-11 13:00 fix: 320 was still too small. The seeded boost span
# (5550-5730, every 0.5 m = ~181 states) and takeoff span (4850-5100,
# every 0.5 m = ~251 states) alone exceed 320, so the cap evicted every
# ordinary 10 m ladder state from the start of the track. The live run was
# training on a ladder covering only 2482-2912 m (the last 430 m of 2917 m).
# 900 holds the 10 m ladder (~292) plus both dense seeded spans (~432).
curriculum_max_states = 900
curriculum_start_line_fraction = 0.35  # 35 percent of rollouts still start from the line
curriculum_frontier_window = 32  # spread starts over the last 320 m, not the last 60 m
# Half the state starts on the frontier, half uniform over the whole ladder, so
# the policy keeps learning the current wall without forgetting earlier track.
curriculum_frontier_fraction = 0.5
curriculum_capture_min_speed_m_per_s = 5.0
# A spun car can slide at 5 m/s; require the velocity component along the track.
curriculum_capture_min_forward_speed_m_per_s = 5.0
curriculum_first_capture_m = 50  # ladder starts 10 m above this, no slots wasted at the line
# Never start a rollout this close to the finish line: a state there finishes in
# about a second and produces degenerate updates.
curriculum_finish_margin_m = 50

# ==== Launch assist ===========================================================
# TMNF reverses at standstill when brake is held (actions 6 to 11). Force
# accelerate while the car is slow, keeping the policy's steering choice.
# The window covers the whole rollout (1M actions), so this is also an
# anti-stall: a greedy policy that holds a steer-only action and coasts to a
# stop (observed 8-16 m before the finish block) gets throttle and drives on.
launch_assist_enabled = True
launch_assist_max_actions = 1_000_000
launch_assist_min_forward_speed_m_per_s = 2.0

plot_race_time_left_curves = False
n_transitions_to_plot_in_distribution_curves = 1000
make_highest_prio_figures = False
apply_randomcrop_augmentation = False
n_pixels_to_crop_on_each_side = 2

max_rollout_queue_size = 3

use_jit = True

# gpu_collectors_count is the number of Trackmania instances that will be launched in parallel.
# It is recommended that users adjust this number depending on the performance of their machine.
# We recommend trying different values and finding the one that maximises the number of batches done per unit of time.
gpu_collectors_count = 2

send_shared_network_every_n_batches = 10
update_inference_network_every_n_actions = 20

target_self_loss_clamp_ratio = 4

# 2026-11-25: user complaint — the agent "does not prioritize speed". With
# final_speed_reward_as_if_duration_s = 0 (old), final-sector speed was NOT
# rewarded, so the agent rode safely through the speed section (5450-5872).
# Set to 1.0: fast runs are now rewarded (speed is as important as doing it fast).
# 2026-11-26 audit: reverted to 0; 0.01*(|v_i|-|v_i-1|) telescopes to a
# boundary term and cannot price final-sector speed.
final_speed_reward_as_if_duration_s = 0
final_speed_reward_per_m_per_s = reward_per_m_advanced_along_centerline * final_speed_reward_as_if_duration_s
# Terminal bonus for crossing the finish line. About 2-3 s of time cost, so
# finishing finally beats cutting the last corner to avoid a crash.
engineered_finish_reward_schedule = [
    (0, 3.0),
]
# Terminal penalty for terminating outside the road corridor (see below).
engineered_off_track_penalty_schedule = [
    (0, -6.0),
]
# While the car is in the last 100 m before the finish line the no-VCP cutoff
# is relaxed from 2 s to 5 s, so a slight after-boost coast/stumble does not
# kill a run that is about to finish.
final_zone_no_vcp_cutoff_ms = 20_000
# Off-track termination and penalty. Applied to all zones: ground sections are
# far wider than 22 m, tube sections already wall-off the car. Telemetry of
# finishing runs (eval_pre_*.jsonl) confirms finishing trajectories never
# exceed this corridor.
off_track_enabled = False
off_track_min_zone = 5600
off_track_corridor_m = 45.0
off_track_below_line_m = 6.0

shaped_reward_dist_to_cur_vcp = -0.1
shaped_reward_min_dist_to_cur_vcp = 2
shaped_reward_max_dist_to_cur_vcp = 25
engineered_reward_min_dist_to_cur_vcp = 5
engineered_reward_max_dist_to_cur_vcp = 25
shaped_reward_point_to_vcp_ahead = 0

threshold_to_save_all_runs_ms = -1

deck_height = -np.inf
game_camera_number = 2

sync_virtual_and_real_checkpoints = True

""" 
============================================      MAP CYCLE     =======================================================

In this section we define the map cycle.

It is a list of iterators, each iterator must return tuples with the following information:
    - short map name        (string):     for logging purposes
    - map path              (string):     to automatically load the map in game. 
                                          This is the same map name as the "map" command in the TMInterface console.
    - reference line path   (string):     where to find the reference line for this map
    - is_explo              (boolean):    whether the policy when running on this map should be exploratory
    - fill_buffer           (boolean):    whether the memories generated during this run should be placed in the buffer 

The map cycle may seem complex at first glance, but it provides a large amount of flexibility:
    - can train on some maps, test blindly on others
    - can train more on some maps, less on others
    - can define multiple reference lines for a given map
    - etc...

The example below defines a simple cycle where the agent alternates between four exploratory runs on map5, and one 
evaluation run on the same map.

map_cycle = [
    repeat(("map5", '"My Challenges/Map5.Challenge.Gbx"', "map5_0.5m_cl.npy", True, True), 4),
    repeat(("map5", '"My Challenges/Map5.Challenge.Gbx"', "map5_0.5m_cl.npy", False, True), 1),
]
"""

nadeo_maps_to_train_and_test = [
    "A01-Race",
    # "A02-Race",
    "A03-Race",
    # "A04-Acrobatic",
    "A05-Race",
    # "A06-Obstacle",
    "A07-Race",
    # "A08-Endurance",
    # "A09-Race",
    # "A10-Acrobatic",
    "A11-Race",
    # "A12-Speed",
    # "A13-Race",
    "A14-Race",
    "A15-Speed",
    "B01-Race",
    "B02-Race",
    "B03-Race",
    # "B04-Acrobatic",
    "B05-Race",
    # "B06-Obstacle",
    # "B07-Race",
    # "B08-Endurance",
    # "B09-Acrobatic",
    "B10-Speed",
    # "B11-Race",
    # "B12-Race",
    # "B13-Obstacle",
    "B14-Speed",
    # "B15-Race",
]

map_cycle = []
# for map_name in nadeo_maps_to_train_and_test:
# short_map_name = map_name[0:3]
# map_cycle.append(repeat((short_map_name, f'"Official Maps\{map_name}.Challenge.Gbx"', f"{map_name}_0.5m_cl2.npy", True, True), 4))
# map_cycle.append(repeat((short_map_name, f'"Official Maps\{map_name}.Challenge.Gbx"', f"{map_name}_0.5m_cl2.npy", False, True), 1))


map_cycle += [
    # repeat(("map5", '"My Challenges/Map5.Challenge.Gbx"', "map5_0.5m_cl.npy", True, True), 4),
    # repeat(("map5", '"My Challenges/Map5.Challenge.Gbx"', "map5_0.5m_cl.npy", False, True), 1),
    # repeat(("map8", '"My Challenges/Map8.Challenge.Gbx"', "map8_0.5m_cl.npy", True, True), 4),
    # repeat(("map8", '"My Challenges/Map8.Challenge.Gbx"', "map8_0.5m_cl.npy", False, True), 1),
    # repeat(("yosh1", '"My Challenges\Yosh1.Challenge.Gbx"', "yosh1_0.5m_clprog.npy", True, True), 4),
    # repeat(("yosh1", '"My Challenges\Yosh1.Challenge.Gbx"', "yosh1_0.5m_clprog.npy", False, True), 1),
    # repeat(("wallb1", "Wallbang_full.Challenge.Gbx", "Wallbang_full_0.5m_cl.npy", True, True), 4),
    # repeat(("wallb1", "Wallbang_full.Challenge.Gbx", "Wallbang_full_0.5m_cl.npy", False, True), 1),
    # repeat(("yosh3", '"My Challenges\Yosh3.Challenge.Gbx"', "yosh3_0.5m_clprog_cut1.npy", True, True), 4),
    # repeat(("yosh3", '"My Challenges\Yosh3.Challenge.Gbx"', "yosh3_0.5m_clprog_cut1.npy", False, True), 1),
    # repeat(("A06", '"Official Maps\White\A06-Obstacle.Challenge.Gbx"', "A06-Obstacle_10m_cl.npy", True, True), 4),
    # repeat(("A06", '"Official Maps\White\A06-Obstacle.Challenge.Gbx"', "A06-Obstacle_10m_cl.npy", False, True), 1),
    # repeat(("A07", '"Official Maps\White\A07-Race.Challenge.Gbx"', "A07-Race_10m_cl.npy", True, True), 4),
    # repeat(("A07", '"Official Maps\White\A07-Race.Challenge.Gbx"', "A07-Race_10m_cl.npy", False, True), 1),
    # repeat(("B01", '"Official Maps\Green\B01-Race.Challenge.Gbx"', "B01-Race_10m_cl.npy", True, True), 4),
    # repeat(("B01", '"Official Maps\Green\B01-Race.Challenge.Gbx"', "B01-Race_10m_cl.npy", False, True), 1),
    # repeat(("B02", '"Official Maps\Green\B02-Race.Challenge.Gbx"', "B02-Race_10m_cl.npy", True, True), 4),
    # repeat(("B02", '"Official Maps\Green\B02-Race.Challenge.Gbx"', "B02-Race_10m_cl.npy", False, True), 1),
    # repeat(("B03", '"Official Maps\Green\B03-Race.Challenge.Gbx"', "B03-Race_10m_cl.npy", True, True), 4),
    # repeat(("B03", '"Official Maps\Green\B03-Race.Challenge.Gbx"', "B03-Race_10m_cl.npy", False, True), 1),
    # repeat(("B05", '"Official Maps\Green\B05-Race.Challenge.Gbx"', "B05-Race_10m_cl.npy", True, True), 4),
    # repeat(("B05", '"Official Maps\Green\B05-Race.Challenge.Gbx"', "B05-Race_10m_cl.npy", False, True), 1),
    # repeat(("hock", "ESL-Hockolicious.Challenge.Gbx", "ESL-Hockolicious_0.5m_cl2.npy", True, True), 4),
    # repeat(("hock", "ESL-Hockolicious.Challenge.Gbx", "ESL-Hockolicious_0.5m_cl2.npy", False, True), 1),
    repeat(("A13", '"A13-Race.Challenge.Gbx"', "A13-Race_0.5m_cl_v5.npy", True, True), 4),
    repeat(("A13", '"A13-Race.Challenge.Gbx"', "A13-Race_0.5m_cl_v5.npy", False, True), 1),
    # repeat(("A02", f'"Official Maps\A02-Race.Challenge.Gbx"', "A02-Race_0.5m_cl2.npy", False, False), 1),
    # repeat(("yellowmile", f'"The Yellow Mile_.Challenge.Gbx"', "YellowMile_0.5m_cl.npy", False, False), 1),
    # repeat(("te86", f'"te 86.Challenge.Gbx"', "te86_0.5m_cl.npy", False, False), 1),
    # repeat(("minishort037", f'"Mini-Short.037.Challenge.Gbx"', "minishort037_0.5m_cl.npy", False, False), 1),
    # repeat(("map3", '"My Challenges\Map3_nowalls.Challenge.Gbx"', "map3_0.5m_cl.npy", False, False), 1),
    # repeat(("wallb1", "Wallbang_full.Challenge.Gbx", "Wallbang_full_0.5m_cl.npy", False, False), 1),
    # repeat(("hock", "ESL-Hockolicious.Challenge.Gbx", "ESL-Hockolicious_0.5m_cl2.npy", False, False), 1),
    # repeat(("A01", f'"Official Maps\A01-Race.Challenge.Gbx"', f"A01-Race_0.5m_cl2.npy", True, True), 4),
    # repeat(("A01", f'"Official Maps\A01-Race.Challenge.Gbx"', f"A01-Race_0.5m_cl2.npy", False, True), 1),
    # repeat(("A02", f'"Official Maps\A02-Race.Challenge.Gbx"', f"A02-Race_0.5m_alyen.npy", True, True), 4),
    # repeat(("A02", f'"Official Maps\A02-Race.Challenge.Gbx"', f"A02-Race_0.5m_alyen.npy", False, True), 1),
    # repeat(("A01", f'"Official Maps\A01-Race.Challenge.Gbx"', f"A01-Race_0.5m_rollin.npy", True, True), 4),
    # repeat(("A01", f'"Official Maps\A01-Race.Challenge.Gbx"', f"A01-Race_0.5m_rollin.npy", False, True), 1),
    # repeat(("A11", f'"Official Maps\A11-Race.Challenge.Gbx"', f"A11-Race_0.5m_cl2.npy", True, True), 4),
    # repeat(("A11", f'"Official Maps\A11-Race.Challenge.Gbx"', f"A11-Race_0.5m_cl2.npy", False, True), 1),
    # repeat(("A15", f'"Official Maps\A15-Speed.Challenge.Gbx"', f"A15-Speed_0.5m_hefest.npy", True, True), 4),
    # repeat(("A15", f'"Official Maps\A15-Speed.Challenge.Gbx"', f"A15-Speed_0.5m_hefest.npy", False, True), 1),
    # repeat(("E02", f'"Official Maps\E02-Endurance.Challenge.Gbx"', f"E02-Endurance_0.5m_karjen.npy", True, True), 4),
    # repeat(("E02", f'"Official Maps\E02-Endurance.Challenge.Gbx"', f"E02-Endurance_0.5m_karjen.npy", False, True), 1),
    # repeat(("minitrial1", f'"Minitrial 1.Challenge.Gbx"', f"minitrial1_0.5m_gizmo-levon.npy", True, True), 4),
    # repeat(("minitrial1", f'"Minitrial 1.Challenge.Gbx"', f"minitrial1_0.5m_gizmo-levon.npy", False, True), 1),
    # repeat(("minitrial1", f'"Minitrial 1.Challenge.Gbx"', f"minitrial1_0.5m_gizmo.npy", True, True), 4),
    # repeat(("minitrial1", f'"Minitrial 1.Challenge.Gbx"', f"minitrial1_0.5m_gizmo.npy", False, True), 1),
    # repeat(("D06", '"Official Maps/D06-Obstacle.Challenge.Gbx"', f"D06-Obstacle_0.5m_darkbringer.npy", True, True), 4),
    # repeat(("D06", '"Official Maps/D06-Obstacle.Challenge.Gbx"', f"D06-Obstacle_0.5m_darkbringer.npy", False, True), 1),
    # repeat(("D06", '"Official Maps/D06-Obstacle.Challenge.Gbx"', f"D06-Obstacle_0.5m_linesight2rollin3.npy", True, True), 4),
    # repeat(("D06", '"Official Maps/D06-Obstacle.Challenge.Gbx"', f"D06-Obstacle_0.5m_linesight2rollin3.npy", False, True), 1),
    # repeat(("D15", '"Official Maps\D15-Endurance.Challenge.Gbx"', f"D15-Endurance_0.5m_gwenlap3.npy", True, True), 4),
    # repeat(("D15", '"Official Maps\D15-Endurance.Challenge.Gbx"', f"D15-Endurance_0.5m_gwenlap3.npy", False, True), 1),
    # repeat(("C12", '"Official Maps\C12-Obstacle.Challenge.Gbx"', f"C12-Obstacle_0.5m_weapon.npy", True, True), 4),
    # repeat(("C12", '"Official Maps\C12-Obstacle.Challenge.Gbx"', f"C12-Obstacle_0.5m_weapon.npy", False, True), 1),
    # repeat(("D15olnc", '"D15-Endurance True One Lap No Cut.Challenge.Gbx"', f"D15-OnelapNocut_0.5m_wirtual.npy", True, True), 4),
    # repeat(("D15olnc", '"D15-Endurance True One Lap No Cut.Challenge.Gbx"', f"D15-OnelapNocut_0.5m_wirtual.npy", False, True), 1),
    # repeat(("E03", '"E03-Endurance No Cut.Challenge.Gbx"', f"E03-Endurance_0.5m_racehansnocutlap3.npy", True, True), 4),
    # repeat(("E03", '"E03-Endurance No Cut.Challenge.Gbx"', f"E03-Endurance_0.5m_racehansnocutlap3.npy", False, True), 1),
    # repeat(("E03", '"E03-Endurance No Cut.Challenge.Gbx"', f"E03-Endurance_0.5m_linesight2racehans3.npy", True, True), 4),
    # repeat(("E03", '"E03-Endurance No Cut.Challenge.Gbx"', f"E03-Endurance_0.5m_linesight2racehans3.npy", False, True), 1),
    # repeat(("A07", f'"Official Maps/A07-Race.Challenge.Gbx"', f"A07-Race_0.5m_raceta.npy", True, True), 4),
    # repeat(("A07", f'"Official Maps/A07-Race.Challenge.Gbx"', f"A07-Race_0.5m_raceta.npy", False, True), 1),
]

# ---------------------------------------------------------------------------
# Seeded curriculum range for the boost section before the finish line.
# The policy enters the two turbo pads unsettled and launches off the track.
# Capturing states inside this zone range is always done, regardless of the
# 10 m spacing, and a fixed share of rollouts starts there so the section
# gets deliberate practice. Zones come from A13-Race_0.5m_cl.npy at 0.5 m.
# Turbo pads at about zones 5596 and 5660.
# ---------------------------------------------------------------------------
boost_seed_map_substring = "A13-Race"
boost_seed_zone_range = (5550, 5730)
# Forced starts must spawn on the clean approach straight, not on the pads.
# Loaded numbering includes the 20-zone preamble, pad A is at zone 5616;
# spawning between 5480 and 5600 leaves 4 to 66 m of clean runway before the pad.
boost_seed_spawn_zone_range = (5480, 5600)
boost_seed_capture_spacing_zones = 1
boost_seed_start_fraction = 0.07

# Step 1 (2026-11-11): ladder filter. Only capture states with at least 3 wheels
# grounded, above the line-tolerance, and inside the final-straight platform.
curriculum_health_filter_enabled = True
curriculum_health_min_zone = 5400
curriculum_platform_x_center = 368.0
curriculum_platform_half_width_m = 18.0
curriculum_min_wheels_grounded = 3
curriculum_height_delta_min_m = -2.0

# Step 2 (2026-11-11): final-straight off-platform termination. Replaces the
# global corridor for the final stretch only. Terminates with the existing -6
# penalty when the car leaves the platform (x outside), or when it has been
# completely airborne for more than 1 s while falling below the reference line.
final_straight_off_platform_enabled = True
final_straight_min_zone = 5450
# 2026-11-11 19:20 (Phase A): the corridor is re-measured from the telemetry.
# The left barrier of the final straight is at x 354.1-356.5 (the car stops
# there after the wall hit), the right side is safe to at least x 378.6, and the
# 32.33 s reference lap crosses the finish gate at x 369.1. The old band
# (368 +/- 18, that is 350 to 386) had the real wall INSIDE it, so a wall hit
# could never be detected and the car ground along it until the rollout timed
# out. The new band is 356 to 384, which contains the reference lane and
# excludes the barrier. Do not narrow it below 14: the reference lap runs 11 to
# 13 m right of x=368.
final_straight_platform_x_center = 370.0
final_straight_platform_half_width_m = 14.0
# 2026-11-12 (Phase D1): the corridor follows the racing line on the right
# side. The band above is a fixed box around x 370, so 356 to 384, but the
# ext5 racing line peaks at x 381.3 in the boost section (zones 5450-5750):
# only 2.7 m from the edge, and the good policy already drives at 382.1. A
# tracking error of a few metres, which the reward barely prices, therefore
# became a dead rollout with a -6.0 penalty and no finish bonus. Both
# collapses of 2026-11-11 and 2026-11-12 ended in exactly that band, and both
# showed the learner removing the braking in the descent, which makes the car
# fly it and land 5 to 15 m to the right.
# The left edge stays where it is (370 - 14 = 356, the measured left barrier),
# so the Phase A protection against grinding along the left wall is untouched.
# The right edge keeps a fixed margin to the line: on the final straight the
# line is at 369 and the edge is at 383, in the boost section the line is at
# 381.3 and the edge is at 395.
final_straight_corridor_follows_line = True
final_straight_corridor_right_margin_m = 14.0
final_straight_below_line_m = 0.0
final_straight_all_wheels_off_cutoff_ms = 1000

# Step 3 (user 2026-11-11): takeoff curriculum, second span on the approach
takeoff_seed_map_substring = "A13-Race"
takeoff_seed_zone_range = (4850, 5100)
takeoff_seed_spawn_zone_range = (4850, 5100)
takeoff_seed_capture_spacing_zones = 1
takeoff_seed_start_fraction = 0.10

# Step 4 (user 2026-11-11): one-time takeoff alignment shaping
# 2026-11-11 19:20 (Phase A): switched off. The ground latch that triggers it
# was updated inside its own "already latched" guard, so the first airborne
# frame (which is every rollout's first frame, the car spawns airborne) turned
# it off for the rest of the rollout: it fired in 558 of 559 replayed rollouts
# as never. The latch bug is fixed in game_instance_manager.py, but the shaping
# itself is not what makes the agent brake (that braking belongs to the
# 13:55 and 14:06 checkpoints, and the 18:10 weights brake 0 of 14 frames
# there), and the reference lap was flown with airtime. It stays off until
# there is evidence that a takeoff alignment term helps.
takeoff_shaping_enabled = False
takeoff_zone_lo = 4780
takeoff_zone_hi = 5130
engineered_takeoff_reward_schedule = [
    (0, 1.0),
]

# Step 5 follow-up (user 2026-11-11): discourage brake actions on the final
# straight and approach (now zones >= 5000, see below). Small per-frame tax; -0.05.
engineered_brake_penalty_schedule = [
    (0, -0.05),
]
# 2026-11-11 19:20 (Phase A): the tax now has a window, not only a lower
# bound. The lower bound at 5680 charged the reference lap for its own
# finishing technique (it brakes 72 percent of its frames from 5680 on and
# still finishes in 32.33 s), while saying nothing about the braking in the
# fly window, where the reference lap brakes 0.0 percent and the policy brakes
# 48.7 percent. The live window is set further down, with the other brake tax
# values.

# 2026-11-11 13:00 rollback: the air reward (zones 0-4450 + fly window
# 5050-5450) and the grounded bonus were introduced at 04:02/04:34 and the
# measured finish rate fell from 71-85% to 3-10%. The air term paid +0.02 per
# engine frame while fully airborne with no distance-to-line gate, so flying
# off the road before the tunnel (no off-track check there) earned about +1.6
# before the 2 s no-VCP cutoff, which is half a finish bonus for crashing.
# Both terms are switched off to restore the 03:59 recipe; the shaping and the
# one-time takeoff alignment stay.
engineered_airborne_reward_schedule = [
    (0, 0.0),
]
engineered_airborne_zone_lo = 0
engineered_airborne_tunnel_lo = 4450
engineered_airborne_tunnel_hi = 5050
engineered_airborne_fly_lo = 5050
engineered_airborne_fly_hi = 5450
# Brake tax window. 2026-11-11 21:55 (Phase B1): moved from "zones >= 5680"
# to the fly window 5050-5450. The old window charged the reference lap for
# its own finishing technique (it brakes 72 percent of its frames from 5680 on
# and still finishes in 32.33 s) and said nothing about the braking in the
# fly window, where the reference lap brakes 0.0 percent and holds 116.8 m/s
# while the policy brakes 34.7 percent in the tube and 38.3 percent in the
# descent.
engineered_brake_penalty_zone_lo = 5050
engineered_brake_penalty_zone_hi = 5450

# 2026-11-20: graded lateral-error cost in the final sector. The old reward
# priced lateral drift only with a -6 cliff at the corridor, so sitting 10 m
# off the line was free. A persistent 8 m offset (4 m excess over the deadband)
# now costs -1.69 over the last 422 m; a 15 m offset costs about -4.6, still
# below the -6 off-track cliff. The brake tax stays unchanged.
# 2026-11-25: user complaint — agent wiggles and hits the wall on speed rails
# (hot zones 5700-5860). Raising the coefficient prices lateral drift harder;
# speed is now up (final_speed_reward_as_if_duration_s) so the downside of
# drifting is even higher. If it keeps wall-hits: widen the deadband or the
# zones, or add a separate wall-proximity shaping term.
# 2026-11-26 audit: reverted. On the recorded final-sector rollouts this
# per-frame cost summed to 21.17 and 27.85 versus a +3.0 finish bonus, so a
# slow off-line finish was worth less than dying. It is absent from every
# winning recipe (v2 32.330 and healthy v5 34.240).
engineered_lateral_penalty_schedule = [
    (0, 0.0),
]
engineered_lateral_penalty_zone_lo = 5450
engineered_lateral_penalty_zone_hi = 5872
engineered_lateral_penalty_deadband_m = 8.0

# Bonus once the car is back down (eval data: touchdown ~zone 5450),
# gated on forward speed so it does not pay a slow crawl.
engineered_grounded_reward_schedule = [
    (0, 0.0),
]
engineered_grounded_zone_lo = 5450
engineered_grounded_min_forward_speed_m_per_s = 40.0
