import cv2

from .tracker import annotate, detect_board


VIDEO_URL = "udp://0.0.0.0:11111"
WINDOW = "Tello Checkerboard Tracking"


def tracking(tello):

    capture = None
    window_open = False

    try:
        print("Starting Tello video stream...")

        # Start video stream using existing Tello connection
        tello.send_command("streamon")

        # Connect to live video
        capture = cv2.VideoCapture(
            VIDEO_URL,
            cv2.CAP_FFMPEG
        )

        if not capture.isOpened():
            raise RuntimeError("Could not open Tello video stream")

        print("Camera tracking started.")
        print("Press Q or ESC to finish tracking.")

        while True:

            success, frame = capture.read()

            if not success:
                print("Unable to receive video frame.")
                break

            # Detect checkerboard
            detection = detect_board(frame)

            # Display tracking information
            if detection is None:
                message = "Target lost"
            else:
                x, y = detection[1]
                message = f"X: {x} px | Y: {y} px"

            print(message)

            # Annotate frame
            display_frame = annotate(frame, detection)

            cv2.imshow(WINDOW, display_frame)
            window_open = True

            # Exit tracking
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:

        if capture is not None:
            capture.release()

        if window_open:
            cv2.destroyWindow(WINDOW)

        # Stop video stream
        tello.send_command("streamoff")

        print("Camera tracking finished.")
