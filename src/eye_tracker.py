import cv2
import mediapipe as mp
import numpy as np

# 1. Setup MediaPipe Face Mesh
# We use refine_landmarks=True to get specific points for the Iris/Pupil
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Setup Webcam
cap = cv2.VideoCapture(0)  # '0' is usually the default webcam

# Iris landmark indices (MediaPipe specific)
# Left eye: Center is 473, Circle points are 474-477
# Right eye: Center is 468, Circle points are 469-472
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

def get_iris_center(landmarks, frame_w, frame_h, iris_indices):
    """Calculates the center and radius of the iris."""
    # Collect the x, y coordinates of the iris points
    iris_points = []
    for index in iris_indices:
        p = landmarks[index]
        # Convert normalized (0-1) coordinates to pixel coordinates
        x, y = int(p.x * frame_w), int(p.y * frame_h)
        iris_points.append([x, y])
    
    iris_points = np.array(iris_points, dtype=np.int32)
    
    # Get the smallest circle that encloses these points
    (cx, cy), radius = cv2.minEnclosingCircle(iris_points)
    
    return (int(cx), int(cy)), int(radius)

print("Eye Tracking Started. Press 'q' to exit.")

while True:
    # 3. Read Frame
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame horizontally for a mirror-like effect
    frame = cv2.flip(frame, 1)
    
    # Convert BGR (OpenCV format) to RGB (MediaPipe format)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 4. Process the frame to find faces
    results = face_mesh.process(rgb_frame)
    
    img_h, img_w = frame.shape[:2]

    if results.multi_face_landmarks:
        # We only take the first detected face
        mesh_points = results.multi_face_landmarks[0].landmark
        
        # --- LEFT EYE TRACKING ---
        center_left, radius_left = get_iris_center(mesh_points, img_w, img_h, LEFT_IRIS)
        # Draw circle: (image, center, radius, color, thickness)
        cv2.circle(frame, center_left, radius_left, (0, 255, 0), 1, cv2.LINE_AA)
        # Draw center dot
        cv2.circle(frame, center_left, 1, (0, 0, 255), -1, cv2.LINE_AA)
        
        # --- RIGHT EYE TRACKING ---
        center_right, radius_right = get_iris_center(mesh_points, img_w, img_h, RIGHT_IRIS)
        cv2.circle(frame, center_right, radius_right, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(frame, center_right, 1, (0, 0, 255), -1, cv2.LINE_AA)

    # 5. Show the result
    cv2.imshow('Eye Tracker', frame)

    # Quit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()