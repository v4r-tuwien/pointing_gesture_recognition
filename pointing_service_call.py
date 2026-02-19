#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from message_filters import ApproximateTimeSynchronizer, Subscriber
from object_detector_msgs.srv import estimate_pointing_gesture

class PointingServiceCaller:

    def __init__(self):
        rospy.init_node('synchronized_image_fetcher')
        self.rgb_image = None
        self.depth_image = None

        rgb_topic = "/hsrb/head_rgbd_sensor/rgb/image_rect_color"
        depth_topic = "/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw"
        rgb_sub = Subscriber(rgb_topic, Image)
        depth_sub = Subscriber(depth_topic, Image)

        ats = ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=5, slop=0.1)
        ats.registerCallback(self.callback)

        # Service client
        self.service_client = rospy.ServiceProxy("/detect_pointing_gesture", estimate_pointing_gesture)

    def call_service(self):
        if self.rgb_image is not None and self.depth_image is not None:
            try:
                response = self.service_client(self.rgb_image, self.depth_image)
            except rospy.ServiceException as e:
                rospy.logerr("Service call failed: %s", e)
        else:
            rospy.logwarn("Waiting for synchronized images...")

    def callback(self, rgb_msg, depth_msg):
        self.rgb_image = rgb_msg
        self.depth_image = depth_msg


if __name__ == "__main__":
    try:
        service_caller = PointingServiceCaller()
        rate = rospy.Rate(10)  # 10 Hz
        while not rospy.is_shutdown():
            service_caller.call_service()
            rate.sleep()
    except rospy.ROSInterruptException:
        pass