#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/indigo/setup.bash
export ROS_PACKAGE_PATH="/opt/lsd_slam:${ROS_PACKAGE_PATH}"
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
export LIBGL_ALWAYS_SOFTWARE=1
export PYTHONUNBUFFERED=1
export DISPLAY=:99
bag=${1:-/data/LSD_room.bag}
rate=${2:-1}
output=/results
mkdir -p "$output"

if [[ "$bag" != --live && "$bag" != --live-map ]]; then
    [[ -r "$bag" ]] || { echo "Cannot read $bag" >&2; exit 2; }
    rosbag info "$bag" >"$output/input-bag.txt"
    for topic in /image_raw /camera_info; do
        if ! grep -Eq "^[[:space:]]*(topics:[[:space:]]*)?$topic[[:space:]]" "$output/input-bag.txt"; then
            echo "Required topic missing: $topic" >&2
            exit 2
        fi
    done
fi

pids=()
cleanup() {
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT
xvfb_args=()
core_display="$DISPLAY"
if [[ "$bag" == --live-map ]]; then
    # The tracker opens a depth debug window. Keep it off the viewer's screen.
    xvfb_args=(-screen 1 800x600x24 -fbdir /tmp)
    core_display="$DISPLAY.1"
fi
Xvfb "$DISPLAY" -screen 0 1280x800x24 -nolisten tcp -ac "${xvfb_args[@]}" >"$output/xvfb.log" 2>&1 &
pids+=("$!")
for ((i=0; i<30; ++i)); do
    if xdotool getdisplaygeometry >/dev/null 2>&1; then break; fi
    sleep 0.3
done
xdotool getdisplaygeometry >/dev/null

roscore >"$output/roscore.log" 2>&1 &
pids+=("$!")
for ((i=0; i<30; ++i)); do
    if timeout 2 rosparam list >/dev/null 2>&1; then break; fi
    sleep 1
done
timeout 3 rosparam list > /dev/null

rosrun lsd_slam_viewer viewer >"$output/viewer.log" 2>&1 &
viewer=$!
pids+=("$viewer")
DISPLAY="$core_display" rosrun lsd_slam_core live_slam image:=/image_raw camera_info:=/camera_info >"$output/slam.log" 2>&1 &
slam=$!
pids+=("$slam")
rostopic echo -p /lsd_slam/pose >"$output/trajectory.csv" 2>"$output/trajectory.log" &
pids+=("$!")
rosbag record -O "$output/map.bag" /lsd_slam/graph /lsd_slam/keyframes /lsd_slam/liveframes >"$output/record.log" 2>&1 &
recorder=$!
pids+=("$recorder")
for ((i=0; i<20; ++i)); do
    kill -0 "$viewer" "$slam"
    if timeout 2 rosnode ping -c 1 /LSD_SLAM >/dev/null 2>&1; then break; fi
    sleep 1
done
timeout 3 rosnode ping -c 1 /LSD_SLAM >/dev/null 2>&1
if [[ "$bag" == --live || "$bag" == --live-map ]]; then
    bridge_args=()
    if [[ "$bag" == --live-map ]]; then
        window=$(timeout 12 xdotool search --sync --onlyvisible --name '^PointCloud Viewer$' | head -n 1)
        xdotool windowmove "$window" 0 0 windowsize "$window" 1280 800 windowraise "$window"
        bridge_args=(--viewer-framebuffer /tmp/Xvfb_screen0)
    fi
    python /usr/local/bin/camera_ros_bridge.py "${bridge_args[@]}" >"$output/camera.log" 2>&1
else
    rosbag play --delay=3 --rate="$rate" "$bag" >"$output/playback.log" 2>&1
fi
sleep 3

window=$(timeout 12 xdotool search --sync --onlyvisible --name '^PointCloud Viewer$' | head -n 1)
xdotool windowfocus "$window" key p
viewer_dir=/opt/lsd_slam/lsd_slam_viewer
cloud="$viewer_dir/pc.ply"
for ((i=0; i<15; ++i)); do
    if [[ -s "$cloud" && ! -e "$viewer_dir/pc_tmp.ply" ]]; then
        break
    fi
    sleep 1
done
if [[ -s "$cloud" && ! -e "$viewer_dir/pc_tmp.ply" ]]; then
    cp "$cloud" "$output/pc.ply"
fi

record_node=$(timeout 5 rosnode list | grep -E '^/record_[0-9]+$')
timeout 5 rosnode kill "$record_node"
for ((i=0; i<20; ++i)); do
    if [[ -s "$output/map.bag" && ! -e "$output/map.bag.active" ]]; then break; fi
    sleep 1
done
[[ -s "$output/map.bag" && ! -e "$output/map.bag.active" ]] || { echo "Map recording did not finish" >&2; exit 1; }
wait "$recorder"
rosbag info "$output/map.bag" >"$output/map-bag.txt"
[[ -s "$output/pc.ply" ]] || { echo "Viewer did not finish exporting pc.ply" >&2; exit 1; }
awk '$1=="element" && $2=="vertex" && $3>0 {print "PLY points:", $3; found=1} $1=="end_header" {exit} END{exit !found}' "$output/pc.ply"
awk 'END { if (NR < 3) exit 1; print "Pose messages:", NR-1 }' "$output/trajectory.csv"
