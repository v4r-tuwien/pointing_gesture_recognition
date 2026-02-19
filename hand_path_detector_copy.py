#!/usr/bin/env python3

# ROS node that takes depth and RGB image streams, detects arm keypoints and publishes pointing arrows, a pointing indicator and right arm joints
# Published topic can be displayed in RVIZ

import rospy
from std_msgs.msg import Bool
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped
from cv_bridge import CvBridge, CvBridgeError
from object_detector_msgs.srv import estimate_pointing_gesture, estimate_pointing_gestureResponse
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Path

import cv2
import numpy as np
import mediapipe as mp
import argparse

from utils import *

class HandPathDetector:
    def __init__(
            self,
            frame_id="head_rgbd_sensor_rgb_frame",
            color_topic="/hsrb/head_rgbd_sensor/rgb/image_rect_color",
            depth_topic="/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw",
            camera_info_topic="/hsrb/head_rgbd_sensor/depth_registered/camera_info",
            model_complexity=1,
            min_detection_confidence=0.9,
            static_image_mode=False,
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
        self.bridge = CvBridge()
        self.video_writer = None
        self.output_file = "output.avi"
        self.fps = 30
        self.timestamps = []

        # Initialize mediapipe pose class
        # self.mp_pose = mp.solutions.pose
        self.mp_pose = mp.solutions.hands

        # Pose detection model complexity (0, 1, 2) can be set as rosparam
        model_complexity = model_complexity
        if model_complexity not in [0, 1, 2]:
            model_complexity = 1
        print(f"Model complexity = {model_complexity}")

        # Setup pose detection model
        # self.pose = self.mp_pose.Pose(static_image_mode=static_image_mode, min_detection_confidence=min_detection_confidence, model_complexity=model_complexity)
        self.pose = self.mp_pose.Hands(static_image_mode=static_image_mode, min_detection_confidence=min_detection_confidence, max_num_hands=1)
        
        self.num_no_landmarks = 0
        self.num_no_keypoints = 0
        self.num_depth_jump = 0
        self.num_depth_zero = 0

        self.start = False
        self.transform_sub = rospy.Subscriber('/vedo/transform', TransformStamped, self.execute)
        rospy.loginfo("Hand Path Detector Initialized")

    def get_arm_keypoints(self, pose_results, rgb_image, depth_image, depth_compensation=True):
        # Extract the x, y coordinates of the arm keypoints from the detected pose keypoints
        # Get depth coordinate from depth image and apply depth compensation (optional)
        
        # Indices of the right arm joints in order: shoulder (12), elbow (14), wrist (16)
        # https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
       
        # Get height and width of the RGB image
        image_height, image_width, _ = rgb_image.shape

        # idxs = [0, 4, 8, 12, 16, 20] # wrist, thumb, index, middle, ring, pinky
        idxs = [5, 9, 13] # Index finger mcp, midle finger mcp, ring finger mcp
        keypoints = []

        # Check if any keypoints are found
        #if pose_results.pose_landmarks:
        if pose_results.multi_hand_landmarks:   
            for i in idxs:
                # Get 2D arm keypoints, transform to pixel coordinates, get depth coordinate from depth image
                #keypoint = pose_results.pose_landmarks.landmark[self.mp_pose.PoseLandmark(i).value]
                keypoint = pose_results.multi_hand_landmarks[0].landmark[self.mp_pose.HandLandmark(i).value]
                x = int(keypoint.x * image_width)
                y = int(keypoint.y * image_height)

                # Get depth coordinate from depth image
                arm_keypoint = get_depth_coordinates(x, y, depth_image)
                if len(arm_keypoint) == 0:
                    self.num_depth_zero += 1
                    continue
                keypoints.append(arm_keypoint)
        else:
            self.num_no_landmarks += 1
            return []
        
        if len(keypoints) == 0:
            self.num_no_keypoints += 1
            return []
    
        # Return the arm keypoints and if the full arm was detected
        return np.mean(np.array(keypoints), axis=0)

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


        except CvBridgeError as e:
            rospy.logerr(f"RGB Image CvBridge Error: {e}")  

        # Perform main pose detection
        pose_results = self.pose.process(rgb_img)

        # Find arm keypoints in pixel coordinates and get corresponding depth
        keypoint = self.get_arm_keypoints(pose_results, rgb_img, depth_img)

        if len(keypoint) == 0:
            return None

        # Convert pixel coordinates and depth to camera coordinates
        keypoint_cc = pixel_to_camera_coordinates(keypoint, np.array(self.camera_info.K).reshape(3, 3))
           
        wrist_point = Point()
        set_point(wrist_point, keypoint_cc)

        return wrist_point
        
    def execute(self, msg):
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
        empty_quat = Quaternion()
        empty_quat.w = 1.0
        empty_quat.x = 0.0
        empty_quat.y = 0.0
        empty_quat.z = 0.0
        rospy.loginfo(f"{len(self.rgb_images)} images received")
        for i, (rgb, depth) in enumerate(zip(self.rgb_images, self.depth_images)):

            wrist_point = self.detect_pointing_gesture(rgb, depth)
            
            if wrist_point is None:
                continue

            # Sometimes the z-coodinate can be off, for now we just check if the change in z is too large
            # and if so we skip the point
            if len(path.poses) > 0:
                z_diff = abs(wrist_point.z - path.poses[-1].pose.position.z)
                if z_diff > 0.2:
                    self.num_depth_jump += 1
                    continue
      
            pose_stamped = PoseStamped()
            pose_stamped.header = rgb.header
            pose_stamped.pose.position = wrist_point
            pose_stamped.pose.orientation = empty_quat
            path.poses.append(pose_stamped)

        rospy.loginfo(f"Publishing path with {len(path.poses)} poses. No landmarks: {self.num_no_landmarks}, No keypoints: {self.num_no_keypoints}. Depth jumps: {self.num_depth_jump}, Depth zeros: {self.num_depth_zero}")
        self.path_pub.publish(path)

        # Save video
        for rgb in self.rgb_images:
            try:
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
        
def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--frame-id', type=str, default='head_rgbd_sensor_rgb_frame')
    parser.add_argument('--color-topic', type=str, default='/hsrb/head_rgbd_sensor/rgb/image_rect_color')
    parser.add_argument('--depth-topic', type=str, default='/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw')
    parser.add_argument('--camera-info-topic', type=str, default='/hsrb/head_rgbd_sensor/depth_registered/camera_info')
    parser.add_argument('--model-complexity', type=int, default=1)
    parser.add_argument('--min-detection-confidence', type=float, default=0.9)
    parser.add_argument('--static-image-mode', type=bool, default=False)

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

   

