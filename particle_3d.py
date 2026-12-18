
import cv2
import mediapipe as mp
import pygame
import numpy as np
import time
import math

from pygame.locals import DOUBLEBUF, OPENGL
from OpenGL.GL import *
from OpenGL.GLU import *


# =====================================
# 1. GESTURE RECOGNITION
# =====================================

def recognize_gesture(hand):

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    fingers = []

    for tip, pip in zip(tips, pips):
        fingers.append(hand[tip].y < hand[pip].y)

    if all(fingers):
        return "OPEN PALM"

    if fingers == [True, True, False, False]:
        return "PEACE SIGN"

    if not any(fingers) and hand[4].y < hand[3].y:
        return "THUMBS UP"

    if not any(fingers):
        return "FIST"

    return "UNKNOWN"


# =====================================
# 2. MEDIAPIPE SETUP
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# =====================================
# 3. PARTICLE SYSTEM
# =====================================

pygame.init()

WIDTH = 1000
HEIGHT = 700

pygame.display.set_caption(
    "AI NEON HAND GESTURE UNIVERSE"
)

pygame.display.set_mode(
    (WIDTH, HEIGHT),
    DOUBLEBUF | OPENGL
)

glEnable(GL_DEPTH_TEST)
glEnable(GL_BLEND)
glBlendFunc(GL_SRC_ALPHA, GL_ONE)
glEnable(GL_POINT_SMOOTH)

glPointSize(3.0)

glMatrixMode(GL_PROJECTION)
glLoadIdentity()

gluPerspective(
    45,
    WIDTH / HEIGHT,
    0.1,
    100.0
)

glMatrixMode(GL_MODELVIEW)


# =====================================
# 4. GENERATE SPHERE PARTICLES
# =====================================

PARTICLE_COUNT = 2500

theta = np.random.uniform(
    0, 2 * math.pi, PARTICLE_COUNT
)

phi = np.random.uniform(
    0, math.pi, PARTICLE_COUNT
)

radius = np.random.uniform(
    1.5, 3.0, PARTICLE_COUNT
)

particles = np.column_stack((
    radius * np.sin(phi) * np.cos(theta),
    radius * np.sin(phi) * np.sin(theta),
    radius * np.cos(phi)
))

# Explosion directions
directions = particles / np.linalg.norm(
    particles, axis=1
)[:, np.newaxis]

# Circular ring particles
ring_angle = np.random.uniform(
    0, 2 * math.pi, PARTICLE_COUNT
)

ring_radius = np.random.uniform(
    2.0, 2.8, PARTICLE_COUNT
)

ring_particles = np.column_stack((
    ring_radius * np.cos(ring_angle),
    ring_radius * np.sin(ring_angle),
    np.random.uniform(-0.04, 0.04, PARTICLE_COUNT)
))


# =====================================
# 5. GENERATE GALAXY
# =====================================

galaxy_radius = np.sqrt(
    np.random.uniform(0, 1, PARTICLE_COUNT)
) * 3

galaxy_angle = (
    np.random.uniform(0, 2 * math.pi, PARTICLE_COUNT)
    + galaxy_radius * 2.5
)

galaxy_z = np.random.uniform(
    -0.12, 0.12, PARTICLE_COUNT
)

galaxy_particles = np.column_stack((
    galaxy_radius * np.cos(galaxy_angle),
    galaxy_radius * np.sin(galaxy_angle),
    galaxy_z
))


# =====================================
# 6. WEBCAM SETUP
# =====================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam not found!")
    pygame.quit()
    raise SystemExit


print("AI NEON PARTICLE UNIVERSE STARTED!")
print("OPEN PALM = CYAN EXPANSION")
print("FIST = BLUE CONTRACTION")
print("PEACE SIGN = PURPLE GALAXY")
print("THUMBS UP = ORANGE EXPLOSION")
print("Press Q or ESC to exit.")


# =====================================
# 7. ANIMATION VARIABLES
# =====================================

clock = pygame.time.Clock()

rotation = 0

current_scale = 1.0
galaxy_mix = 0.0
explosion_strength = 0.0

# Starting particle color
current_color = np.array([0.2, 0.5, 1.0])

running = True
gesture = "SHOW YOUR HAND"


# =====================================
# 8. MAIN PROGRAM
# =====================================

try:

    with HandLandmarker.create_from_options(options) as landmarker:

        while running:

            # Pygame events
            for event in pygame.event.get():

                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            if not running:
                break

            # Webcam frame
            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable!")
                break

            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = time.monotonic_ns() // 1_000_000

            result = landmarker.detect_for_video(
                mp_image, timestamp
            )

            gesture = "SHOW YOUR HAND"

            # Hand detection
            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                gesture = recognize_gesture(hand)

                points = []

                for landmark in hand:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                for start, end in CONNECTIONS:

                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        2
                    )

                for x, y in points:

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 0, 255),
                        -1
                    )

                cv2.putText(
                    frame,
                    "HAND DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "SHOW YOUR HAND",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.putText(
                frame,
                gesture,
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 255),
                2
            )

            cv2.imshow("AI Hand Tracking", frame)


            # =================================
            # 9. GESTURE EFFECTS
            # =================================

            target_scale = 1.0
            target_galaxy = 0.0
            target_explosion = 0.0

            # Default blue
            target_color = np.array([0.2, 0.5, 1.0])

            if gesture == "OPEN PALM":

                target_scale = 1.8
                target_color = np.array([0.0, 0.9, 1.0])

            elif gesture == "FIST":

                target_scale = 0.15
                target_color = np.array([0.1, 0.3, 1.0])

            elif gesture == "PEACE SIGN":

                target_galaxy = 1.0
                target_color = np.array([0.7, 0.1, 1.0])

            elif gesture == "THUMBS UP":

                target_explosion = 2.8
                target_color = np.array([1.0, 0.25, 0.03])


            # Smooth transitions
            smooth_speed = 0.04

            current_scale += (
            target_scale - current_scale
            ) * smooth_speed

            galaxy_mix += (
                target_galaxy - galaxy_mix
            ) * 0.08

            explosion_strength += (
                target_explosion - explosion_strength
            ) * 0.08

            current_color += (
                target_color - current_color
            ) * 0.08


            # =================================
            # 10. PARTICLE POSITION
            # =================================

            animated_particles = (
                particles * (1 - galaxy_mix)
                + galaxy_particles * galaxy_mix
            )

            animated_particles = (
                animated_particles * current_scale
            )


            # =================================
            # 11. DRAW NEON PARTICLES
            # =================================

            glClearColor(0.005, 0.002, 0.025, 1.0)

            glClear(
                GL_COLOR_BUFFER_BIT |
                GL_DEPTH_BUFFER_BIT
            )

            glLoadIdentity()

            glTranslatef(0, 0, -8)

            glRotatef(rotation, 0, 1, 0)
            glRotatef(rotation * 0.5, 1, 0, 0)

            glBegin(GL_POINTS)

            for i, point in enumerate(animated_particles):

                x, y, z = point

                # Breathing animation
                pulse = 1 + 0.08 * math.sin(
                    rotation * 0.04 + i * 0.02
                )

                # Explosion effect
                wave = 0.5 + 0.5 * math.sin(
                    rotation * 0.08 + i * 0.03
                )

                explosion = (
                    explosion_strength * wave
                )

                x = x * pulse + directions[i][0] * explosion
                y = y * pulse + directions[i][1] * explosion
                z = z * pulse + directions[i][2] * explosion

                # Neon color variation
                brightness = (
                    0.55 + 0.45 * (
                        0.5 + 0.5 * math.sin(i * 0.025)
                    )
                )

                color = np.clip(
                    current_color * brightness,
                    0,
                    1
                )

                glColor4f(
                    float(color[0]),
                    float(color[1]),
                    float(color[2]),
                    0.95
                )

                glVertex3f(x, y, z)

            glEnd()

            pygame.display.flip()

            rotation += 0.35

            # Exit using Q or ESC
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                running = False

            clock.tick(60)


finally:

    camera.release()
    cv2.destroyAllWindows()
    pygame.quit()

    print("NEON PARTICLE UNIVERSE CLOSED!")
