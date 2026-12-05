"""Relay rectified frames to ROS and optionally stream the official viewer."""

import argparse
import math
import mmap
import socket
import struct
from contextlib import closing
from threading import Event, Thread

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header


CALIBRATION = struct.Struct('!II9d')
TIMESTAMP = struct.Struct('!d')
JPEG_LENGTH = struct.Struct('!I')
XWD_HEADER = struct.Struct('>25I')
XWD_COLOR_SIZE = 12


def publish_frames(stream, images, camera_info):
    values = CALIBRATION.unpack(stream.read(CALIBRATION.size))
    width, height = values[:2]
    intrinsic = list(values[2:])
    if not (0 < width <= 1920 and 0 < height <= 1080):
        raise ValueError('Unsupported camera resolution')
    if any(math.isnan(v) or math.isinf(v) for v in intrinsic) or min(intrinsic[0], intrinsic[4]) <= 0:
        raise ValueError('Invalid camera intrinsics')

    info = CameraInfo(
        width=width, height=height, distortion_model='plumb_bob',
        D=[0.0] * 5, K=intrinsic,
        R=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        P=intrinsic[:3] + [0.0] + intrinsic[3:6] + [0.0] + intrinsic[6:] + [0.0],
    )
    print('Receiving {0}x{1} rectified frames'.format(width, height))
    count = 0
    while not rospy.is_shutdown():
        stamp = stream.read(TIMESTAMP.size)
        if not stamp:
            break
        (timestamp,) = TIMESTAMP.unpack(stamp)
        pixels = stream.read(width * height)
        if len(pixels) != width * height:
            raise ValueError('Incomplete camera frame')
        header = Header(stamp=rospy.Time.from_sec(timestamp), frame_id='camera_optical_frame')
        info.header = header
        camera_info.publish(info)
        images.publish(Image(
            header=header, width=width, height=height,
            encoding='mono8', is_bigendian=0, step=width, data=pixels,
        ))
        count += 1
    print('Published {0} frame(s)'.format(count))


def send_viewer_frames(client, filename, stop):
    count = 0
    try:
        with open(filename, 'rb') as source:
            with closing(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)) as framebuffer:
                header = XWD_HEADER.unpack(framebuffer[:XWD_HEADER.size])
                offset, version = header[:2]
                width, height = header[4:6]
                byte_order = header[7]
                bits_per_pixel, row_bytes = header[11:13]
                masks = header[14:17]
                if version != 7 or byte_order != 0 or bits_per_pixel != 32 or masks != (0xff0000, 0xff00, 0xff):
                    raise ValueError('Unsupported Xvfb pixel format')
                offset += header[19] * XWD_COLOR_SIZE
                pixels = np.ndarray(
                    (height, width, 4), dtype=np.uint8, buffer=framebuffer,
                    offset=offset, strides=(row_bytes, 4, 1),
                )
                scale = min(1.0, 960.0 / width)
                target = (int(width * scale), int(height * scale))
                while not stop.is_set():
                    bgr = cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
                    preview = cv2.resize(bgr, target, interpolation=cv2.INTER_AREA)
                    ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        raise RuntimeError('Unable to encode the viewer frame')
                    payload = jpeg.tostring()
                    client.sendall(JPEG_LENGTH.pack(len(payload)) + payload)
                    count += 1
                    stop.wait(0.125)
                del pixels
    except (IOError, ValueError, RuntimeError, cv2.error) as error:
        if not stop.is_set():
            print('Viewer stream stopped: {0}'.format(error))
    finally:
        print('Sent {0} viewer frame(s)'.format(count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--viewer-framebuffer')
    args = parser.parse_args()
    rospy.init_node('windows_camera_bridge')
    images = rospy.Publisher('/image_raw', Image, queue_size=1)
    camera_info = rospy.Publisher('/camera_info', CameraInfo, queue_size=1, latch=True)
    with closing(socket.socket()) as server:
        server.bind(('0.0.0.0', 8765))
        server.listen(1)
        server.settimeout(75)
        print('Waiting for Windows camera')
        client, _ = server.accept()
        with closing(client):
            client.settimeout(30)
            client.sendall(b'\x01')
            stop = Event()
            viewer = None
            if args.viewer_framebuffer:
                viewer = Thread(target=send_viewer_frames, args=(client, args.viewer_framebuffer, stop))
                viewer.daemon = True
                viewer.start()
            try:
                with closing(client.makefile('rb')) as stream:
                    publish_frames(stream, images, camera_info)
            finally:
                if viewer is not None:
                    stop.set()
                    viewer.join(2)


if __name__ == '__main__':
    main()
