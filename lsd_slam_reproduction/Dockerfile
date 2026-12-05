FROM ros:indigo-ros-base
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ros-indigo-rosbuild ros-indigo-cv-bridge \
    ros-indigo-dynamic-reconfigure ros-indigo-libg2o libeigen3-dev \
    liblapack-dev libblas-dev freeglut3-dev libqglviewer-dev \
    libsuitesparse-dev libx11-dev libgl1-mesa-dri xvfb xauth xdotool

COPY upstream /opt/lsd_slam
# The Linux generator executes CFG scripts directly and rejects apostrophes in help text.
RUN find /opt/lsd_slam \( -name '*.cfg' -o -name '*.msg' \) -exec sed -i 's/\r$//' {} + && \
    sed -i -e "s/point's/point/g" -e "s/keyframe's/keyframe/g" \
        /opt/lsd_slam/lsd_slam_viewer/cfg/LSDSLAMViewerParams.cfg && \
    sed -i -e "s/what's/what is/g" -e "s/Keyframe's/Keyframe/g" \
        /opt/lsd_slam/lsd_slam_core/cfg/LSDDebugParams.cfg && \
    source /opt/ros/indigo/setup.bash && \
    export ROS_PACKAGE_PATH="/opt/lsd_slam:${ROS_PACKAGE_PATH}" && \
    rosmake lsd_slam && \
    test -x /opt/lsd_slam/lsd_slam_core/bin/live_slam && \
    test -x /opt/lsd_slam/lsd_slam_core/bin/dataset_slam && \
    test -x /opt/lsd_slam/lsd_slam_viewer/bin/viewer

COPY run-room.sh /usr/local/bin/run-room
COPY camera_ros_bridge.py /usr/local/bin/camera_ros_bridge.py
ENTRYPOINT ["/bin/bash", "/usr/local/bin/run-room"]
