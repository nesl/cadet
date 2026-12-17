"""Central configuration for the standalone AV pipeline.

Derived from ERDOS Pylot (Apache-2.0); see the project NOTICE.
"""
# Scenario params

import os

# ---------------------------------------------------------------------------
# Paths. Defaults resolve relative to this repo; override via environment:
#   CADET_DEPS_DIR    -> model weights / label files   (default: <repo>/dependencies)
#   CADET_OUTPUT_DIR  -> run outputs, logs, metrics     (default: <repo>/outputs)
#   CADET_COCO_LABELS -> COCO class-label file          (default: <deps>/models/coco.names)
# ---------------------------------------------------------------------------
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))   # <repo>/examples/av_pipeline
_REPO_ROOT = os.path.dirname(os.path.dirname(_PKG_DIR))  # <repo>
DEPS_DIR = os.environ.get('CADET_DEPS_DIR', os.path.join(_REPO_ROOT, 'dependencies'))
OUTPUT_DIR = os.environ.get('CADET_OUTPUT_DIR', os.path.join(_REPO_ROOT, 'outputs'))

tracker_type    = 'sort' # ['sort', 'deep_sort']
prediction_type = 'linear' # ['linear', 'r2p2']
planner_type    = 'waypoints' # ['waypoints', 'fot', 'hybrid', 'rrtstar']
controller_type = 'mpc' # ['pid', 'mpc']

distributed = True # [True, False]
perception_loc  = 'local' # ['local', 'cloud']
control_loc = 'local' # ['local', 'cloud']

local_server = os.environ.get('CADET_LOCAL_SERVER', '127.0.0.1')
local_port = int(os.environ.get('CADET_LOCAL_PORT', '5010'))
cloud_server = os.environ.get('CADET_CLOUD_SERVER', '0.0.0.0')
cloud_port = int(os.environ.get('CADET_CLOUD_PORT', '5002'))

deadline_enforcement = 'none' # ['none', 'static', 'dynamic']
tracking_deadline = None
planning_deadline = None

detector_type = 'yolo' 

# Simulator params

simulator_host = '127.0.0.1'
simulator_port = 2000
simulator_timeout = 10

simulator_camera_frequency = -1

camera_image_width = 960
camera_image_height = 512
camera_fov = 90.0

simulator_control_frequency = -1
simulator_fps = 10

# Service params

host="0.0.0.0"
port=5010

device='cpu' # used by torch for r2p2 computation

# Taken from control/flags.py

min_pid_steer_waypoint_distance = 5
min_pid_speed_waypoint_distance = 5

stop_for_traffic_lights = False
stop_for_people = False
stop_for_vehicles = False
stop_at_uncontrolled_junctions = False

traffic_light_min_distance = 5
traffic_light_max_distance = 20
traffic_light_max_angle = 0.6
vehicle_max_distance = 15
vehicle_max_angle = 0.4
person_distance_hit_zone = 35
person_angle_hit_zone = 0.15
person_distance_emergency_zone = 15
person_angle_emergency_zone = 0.5

throttle_max = 1.0
steer_gain = 0.5
brake_max = 1.0
coast_factor = 1.75

# Taken from prediction/flags.py

prediction_radius = 50
prediction_num_past_steps = 5
prediction_num_future_steps = 30
prediction_ego_agent = False
r2p2_model_path = os.path.join(DEPS_DIR, 'models', 'prediction', 'r2p2', 'r2p2-model.pt')

# Taken from planning/flags.py
target_speed = 10.0
obstacle_radius = 1.0
num_waypoints_ahead = 30
num_waypoints_behind = 10
obstacle_filtering_distance = 1.0

# Taken from perception/flags.py

static_obstacle_distance_threshold = 50.0
dynamic_obstacle_distance_threshold = 75.0

traffic_light_det_min_score_threshold = 0.3

tracking_num_steps = 10

min_matching_iou=0.5
obstacle_track_max_age=3
deep_sort_tracker_weights_path=os.path.join(DEPS_DIR, 'models', 'tracking', 'deep-sort-carla', 'feature_extractor')

obstacle_detection_gpu_index = 0
obstacle_detection_model_paths=os.path.join(DEPS_DIR, 'models', 'obstacle_detection', 'faster-rcnn')
path_coco_labels = os.environ.get('CADET_COCO_LABELS', os.path.join(DEPS_DIR, 'models', 'coco.names'))
obstacle_detection_min_score_threshold = 0.5

timestamp_log_file = os.path.join(OUTPUT_DIR, 'timestamp_log.txt')

# Detector weights and device (the Ch3 pipeline fixed both).
detector_weights = 'yolov8x.pt'
detector_device = 0

# Constant-time-headway gap law. Off, the controller is the Ch3 one; on, both
# controllers follow a reference speed v_ref = v_lead + gap_kg * (gap - desired)
# (v_lead replaced by v_ego when gap_ff is off),
# with desired = gap_d0 + gap_h * v_ego, and the planner's stop-for-vehicles
# speed factor still applies.
gap_law = False
gap_d0 = 15.0        # m, target gap at standstill
gap_h = 1.5          # s
gap_kg = 0.6         # (m/s) per m of gap error
gap_ff = True        # leader-speed feedforward; off, v_ref = v_ego + gap_kg * error
gap_vcap = 15.0      # m/s, reference speed cap
gap_pid_kp = 0.06    # throttle per km/h of speed error
gap_pid_ki = 0.01
ego_half_length = 2.45  # m, subtracted from the perceived distance to give the bumper gap
# Leader lost: 'coast' keeps the last estimated leader speed for gap_coast_s and
# then ramps the reference down at gap_coast_decel; 'ch3_stop' holds the last
# plan for gap_hold_s and then brakes.
gap_fallback = 'coast'
gap_hold_s = 1.0     # s
gap_coast_s = 2.0    # s
gap_coast_decel = 1.5  # m/s^2
# Integral on the gap error, with anti-windup.
gap_integral = False
gap_ki = 0.05        # (m/s) per m*s of gap error
gap_int_clamp = 1.5  # m/s
gap_int_lo = -3.0    # m: integrate only while the gap error is within [lo, hi]
gap_int_hi = 6.0
# Slew-limited variant: rate-limited reference and command, integral on.
gap_v21 = False
gap_vref_slew = 2.0  # m/s^2
gap_u_slew = 0.12    # throttle-brake units per control update
