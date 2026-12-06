# opencv provides the camera connection and frame reading methods
import cv2
 
# EOS Webcam Utility is camera 1 through Media Foundation on this PC.
# Indices can change if camera devices are added or removed.
CAMERA_INDEX = 0
CAMERA_BACKEND = cv2.CAP_MSMF
 
# open one connection that can be reused throughout the preview
def open_cam():
    # select the verified Canon source explicitly; do not fall back to the laptop
    cap = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    # check whether the operating system allowed the camera connection
    if not cap.isOpened():
        # release the attempted connection before reporting that opening failed
        cap.release()
        raise RuntimeError(
            "Could not open EOS Webcam Utility "
            f"(camera {CAMERA_INDEX}, Media Foundation). "
            "Check the camera connection and close other camera apps."
        )

    # return the camera object so other functions can read from the same connection
    return cap #camera connection variable

# the caller passes in the camera object created by open_cam
def read_frame(cap):
    # each call returns one frame of the live preview
    # read returns a success flag together with the captured image pixels
    success, frame = cap.read()

    # an unsuccessful read has no usable image to pass to the display
    if not success or frame is None or frame.size == 0:
        raise RuntimeError("Could not read a frame from EOS Webcam Utility.")

    return frame
 
# release the webcam
def close_cam(cap):
    # releasing the camera makes it available to other applications after closing
    cap.release()
