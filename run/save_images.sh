PYTHONPATH=$PWD/aic_serl .pixi/envs/hilserl/bin/python - <<'PY'
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
import cv2

topic = "/center_camera/image"
out = "data/center_camera.png"

class Grab(Node):
    def __init__(self):
        super().__init__("grab_one_image")
        self.sub = self.create_subscription(Image, topic, self.cb, 10)

    def cb(self, msg):
        channels = 3
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        img = arr.reshape(msg.height, msg.step)[:, :msg.width * channels]
        img = img.reshape(msg.height, msg.width, channels)
        cv2.imwrite(out, img[:, :, ::-1])
        print(f"saved {out}, shape={img.shape}")
        raise SystemExit

rclpy.init()
node = Grab()
rclpy.spin(node)
PY