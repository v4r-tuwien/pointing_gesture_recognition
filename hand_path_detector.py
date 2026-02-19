#!/usr/bin/env python3

# ROS node that takes depth and RGB image streams, detects arm keypoints and publishes pointing arrows, a pointing indicator and right arm joints
# Published topic can be displayed in RVIZ

from requests import options
import rospy
from std_msgs.msg import Bool
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped, Pose
from cv_bridge import CvBridge, CvBridgeError
from object_detector_msgs.srv import estimate_pointing_gesture, estimate_pointing_gestureResponse
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Path

import cv2
import numpy as np
import os
from scipy.spatial.transform import Rotation as R

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

import argparse
from utils import *


IDXS =  [solutions.hands.HandLandmark.WRIST,
         solutions.hands.HandLandmark.INDEX_FINGER_MCP,
         solutions.hands.HandLandmark.MIDDLE_FINGER_MCP,
         solutions.hands.HandLandmark.RING_FINGER_MCP,
         solutions.hands.HandLandmark.PINKY_MCP]


class HandPathDetector:
    def __init__(
            self,
            frame_id="head_rgbd_sensor_rgb_frame",
            color_topic="/hsrb/head_rgbd_sensor/rgb/image_rect_color",
            depth_topic="/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw",
            camera_info_topic="/hsrb/head_rgbd_sensor/depth_registered/camera_info",
            model_complexity=1,
            min_detection_confidence=0.1,
            static_image_mode=False,
            user_inputs=False,
                ):
        
        print("Starting Hand Path Detector with:")
        print(f"Frame ID: {frame_id}")
        print(f"Color topic: {color_topic}")
        print(f"Depth topic: {depth_topic}")
        print(f"Camera info topic: {camera_info_topic}")
        print(f"Model complexity: {model_complexity}")
        print(f"Min detection confidence: {min_detection_confidence}")
        print(f"Static image mode: {static_image_mode}")

        # Passed Parameters
        rospy.loginfo('Waiting for camera info...')
        self.camera_info = rospy.wait_for_message(camera_info_topic, CameraInfo)

        self.depth_encoding = "16UC1" #rospy.get_param('/pose_estimator/depth_encoding')
        self.depth_scale = 1000 # rospy.get_param('/pose_estimator/depth_scale')        
        self.frame_id = frame_id
   
        # Synchronize RGB and depth image streams
        rgb_sub = Subscriber(color_topic, Image)
        depth_sub = Subscriber(depth_topic, Image)
        ats = ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=5, slop=0.1)
        ats.registerCallback(self.callback)
        self.rgb_images = []
        self.depth_images = []

        # Path Pub
        self.path_pub = rospy.Publisher('/pointing/path', Path, queue_size=10)

        # Setup CvBridge to convert ROS messages to OpenCV readable images
        base_path = os.path.dirname(os.path.abspath(__file__))
        
        self.bridge = CvBridge()
        self.video_writer = None
        self.output_file = os.path.join(base_path, 'output.avi')
        self.fps = 15
        self.timestamps = []

        base_options = python.BaseOptions(model_asset_path=os.path.join(base_path, 'hand_landmarker.task'))
        options = vision.HandLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=min_detection_confidence, min_tracking_confidence=0.5)
        self.detector = vision.HandLandmarker.create_from_options(options)

        self.num_no_landmarks = 0
        self.num_no_keypoints = 0
        self.num_depth_jump = 0
        self.num_depth_zero = 0
        self.too_few_keypoints = 0

        self.user_inputs = True
        self.start = False
        self.transform_sub = rospy.Subscriber('/vedo/transform', TransformStamped, self.execute)
        rospy.loginfo("Hand Path Detector Initialized")

    def get_arm_keypoints(self, pose_results, rgb_image, depth_image, depth_compensation=True):
        image_height, image_width, _ = rgb_image.shape

        keypoints = np.zeros((3, 21)) # x, y, depth for each keypoint, in total there are 21 keypoints
        hand_landmarks_list = pose_results.hand_landmarks

        if hand_landmarks_list is None or len(hand_landmarks_list) == 0:
            self.num_no_landmarks += 1
            return []

        added = 0
        depth_error = 0
        for landmark in hand_landmarks_list:
            for i in IDXS:
                keypoint = landmark[i]
                x = int(keypoint.x * image_width)
                y = int(keypoint.y * image_height)

                # Get depth coordinate from depth image
                arm_keypoint = get_depth_coordinates(x, y, depth_image, filter_width=7)
                if len(arm_keypoint) == 0:
                    depth_error += 1
                    continue
                keypoints[:, i] = np.array(arm_keypoint)
                added += 1

        if depth_error == len(IDXS):
            self.num_depth_zero += 1
            return []

        if added == 0:
            self.num_no_keypoints += 1
            return []

        return keypoints

    def detect_pointing_gesture(self, rgb, depth):
     
        try:
            depth.encoding = self.depth_encoding
            depth_img = CvBridge().imgmsg_to_cv2(depth, self.depth_encoding)
            depth_img = depth_img/int(self.depth_scale)
        except CvBridgeError as e:
            rospy.logerr(f"Depth Image CvBridge Error: {e}")

        try:
            # Convert ROS Image message to OpenCV image with rgb8 encoding
            rgb_img = self.bridge.imgmsg_to_cv2(rgb, "bgr8")
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB) 
        except CvBridgeError as e:
            rospy.logerr(f"RGB Image CvBridge Error: {e}")  

        # Perform main pose detection
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        pose_results = self.detector.detect(mp_image)

        # Find arm keypoints in pixel coordinates and get corresponding depth
        keypoints = self.get_arm_keypoints(pose_results, rgb_img, depth_img)

        if len(keypoints) == 0:
            return None

        # if keypoints[IDXS[0]][0] == 0:
        #     # No wrist keypoint detected, cannot estimate normal
        #     self.too_few_keypoints += 1
        #     return None

        # Convert pixel coordinates and depth to camera coordinates
        keypoints_cc = []
        for i in IDXS:
            keypoints_cc.append(np.array(pixel_to_camera_coordinates(keypoints[:, i], np.array(self.camera_info.K).reshape(3, 3))))

        if len(keypoints) < 3:
            self.too_few_keypoints += 1
            return None

        # # All keypoints detected
        # d1 = keypoints_cc[-1] - keypoints_cc[1] # Vector from leftmost to rightmost knuckle
        # d2 = keypoints_cc[0] - keypoints_cc[1]  # Vector from leftmost knuckle to wrist

        # normal = np.cross(d2, d1) # Normal vector, should point roughly up from the hand surface
        # normal = normal / np.linalg.norm(normal)

        keypoint_cc = np.mean(np.array(keypoints_cc), axis=0)

        wrist_pose = Pose()
        wrist_pose.position.x = keypoint_cc[0]
        wrist_pose.position.y = keypoint_cc[1]
        wrist_pose.position.z = keypoint_cc[2]
        # wrist_pose.orientation = self.normal_to_quaternion(normal) # TODO: Currently not using normal

        return wrist_pose

    def execute(self, msg):
        if self.user_inputs:
            rospy.loginfo("Received Transform. Press Enter to start...")
            input()
            self.start = True
            self.rgb_images = []
            self.depth_images = []
            rospy.loginfo("Hand Path Detector Started. Press Enter to stop...")
            input()
            rospy.loginfo("Hand Path Detector Stopped")
            self.start = False
        else:
            rospy.loginfo("Received Transform. Waiting for 5 seconds so you can get ready...")
            rospy.sleep(5.0)
            rospy.loginfo("Starting Hand Path Detector")
            self.start = True
            self.rgb_images = []
            self.depth_images = []
            rospy.sleep(15.0)
            rospy.loginfo("Stopping Hand Path Detector")
            self.start = False

        path = Path()
        path.header = self.rgb_images[-1].header
        path.poses = []
        rospy.loginfo(f"{len(self.rgb_images)} images received")
        for i, (rgb, depth) in enumerate(zip(self.rgb_images, self.depth_images)):

            wrist_pose = self.detect_pointing_gesture(rgb, depth)

            if wrist_pose is None:
                continue

            # Sometimes the z-coodinate can be off, for now we just check if the change in z is too large
            # and if so we skip the point
            if len(path.poses) > 0:
                z_diff = abs(wrist_pose.position.z - path.poses[-1].pose.position.z)
                if z_diff > 0.2:
                    self.num_depth_jump += 1
                    continue
      
            pose_stamped = PoseStamped()
            pose_stamped.header = rgb.header
            pose_stamped.pose = wrist_pose
            path.poses.append(pose_stamped)

        rospy.loginfo(f"Publishing path with {len(path.poses)} poses. No landmarks: {self.num_no_landmarks}, Too few keypoints: {self.too_few_keypoints}. Depth jumps: {self.num_depth_jump}, Depth zeros: {self.num_depth_zero}")
        self.path_pub.publish(path)

        for rgb in self.rgb_images:
            try:
                # Convert ROS Image message to OpenCV image with rgb8 encoding
                rgb_img = self.bridge.imgmsg_to_cv2(rgb, "bgr8")

                if self.video_writer is None:
                    height, width = rgb_img.shape[:2]
                    self.frame_size = (width, height)
                    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                    self.video_writer = cv2.VideoWriter(self.output_file, fourcc, self.fps, self.frame_size)
                    if not self.video_writer.isOpened():
                        rospy.logerr("Failed to open video writer.")
                        return
            except CvBridgeError as e:
                rospy.logerr(f"RGB Image CvBridge Error: {e}")  
                continue

            self.video_writer.write(rgb_img)
            self.timestamps.append(rgb.header.stamp.to_sec())

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
            rospy.loginfo(f"Video saved to {self.output_file}")
        cv2.destroyAllWindows()
        with open("timestamps.txt", "w") as f:
            for ts in self.timestamps:
                f.write(f"{ts}\n")


    def callback(self, rgb_msg, depth_msg):
        if self.start:
            self.rgb_images.append(rgb_msg)
            self.depth_images.append(depth_msg)

    def normal_to_quaternion(self, normal):
        '''
        Converts a normal vector to a quaternion. The normal vector is used to calculate a angle-axis representation, which is then transformed to a quaternion.
        (https://en.wikipedia.org/wiki/Axis%E2%80%93angle_representation#Rotation_vector)
        
        Parameters
        ----------
        normal: np.array
            The normal vector

        Returns
        -------
        quat: geometry_msgs/Quaternion
            The quaternion
        '''
        normal /= np.linalg.norm(normal)

        ref = np.array([0, 1, 0]) # TODO: Check on how to actually get the reference frame

        if np.allclose(normal, ref):
            return np.array([0, 0, 0, 1])
        if np.allclose(normal, -ref):
            return np.array([1, 0, 0, 0])
        else:
            axis = np.cross(ref, normal)
            angle = np.arccos(np.dot(ref, normal))
            R1 = R.from_rotvec(axis * angle)

            # Apply additional -90° rotation around X
            quat = (R1 * R.from_euler('x', -90, degrees=True)).as_quat() # TODO: This is a bit hacky, find a better solution 
            
        quat_msg = Quaternion()
        quat_msg.x = quat[0]
        quat_msg.y = quat[1]
        quat_msg.z = quat[2]
        quat_msg.w = quat[3]

        return quat_msg
        
def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frame-id', type=str, default='head_rgbd_sensor_rgb_frame')
    parser.add_argument('--color-topic', type=str, default='/hsrb/head_rgbd_sensor/rgb/image_rect_color')
    parser.add_argument('--depth-topic', type=str, default='/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw')
    parser.add_argument('--camera-info-topic', type=str, default='/hsrb/head_rgbd_sensor/depth_registered/camera_info')
    parser.add_argument('--model-complexity', type=int, default=1)
    parser.add_argument('--min-detection-confidence', type=float, default=0.5)
    parser.add_argument('--static-image-mode', type=bool, default=False)
    parser.add_argument('--user-inputs', action='store_true', help='Wait for user input to start and stop detection')

    opt = parser.parse_args()
    return opt

if __name__ == "__main__":
    rospy.init_node('pointingdetector')
    opt = parse_opt()
    try:
        HandPathDetector(**vars(opt))
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

   

