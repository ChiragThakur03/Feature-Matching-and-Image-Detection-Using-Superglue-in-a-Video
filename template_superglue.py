import cv2
import torch
import numpy as np
from datetime import datetime
from tqdm import tqdm
import sys


# ADD SUPERGLUE PATH
sys.path.append("./SuperGluePretrainedNetwork")

from models.superpoint import SuperPoint
from models.superglue import SuperGlue


# CONFIG
TEMPLATE_PATH = "test3.png"
VIDEO_PATH = "test.mp4"
OUTPUT_VIDEO = "tracked_superglue.mp4"
COMPARISON_IMAGE = (
    f"comparison_superglue_"
    f"{datetime.now().strftime('%H%M%S')}.jpg"
)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# SETTINGS
SKIP_FRAMES = 1
MIN_MATCHES = 8
RESIZE_WIDTH = 640
LR_SIZE = 128
print(f"🚀 Using Device: {DEVICE}")


# HELPER FUNCTION
def ensure_tensor(x):

    if isinstance(x, (list, tuple)):
        x = x[0]

    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)

    return x


# LOAD MODELS
superpoint = SuperPoint({
    'nms_radius': 4,
    'keypoint_threshold': 0.002,
    'max_keypoints': 2048
}).eval().to(DEVICE)

superglue = SuperGlue({
    'weights': 'indoor',
    'sinkhorn_iterations': 20,
    'match_threshold': 0.2,
}).eval().to(DEVICE)

print("✅ Models Loaded")


# LOAD TEMPLATE
template_bgr = cv2.imread(TEMPLATE_PATH)

if template_bgr is None:
    raise FileNotFoundError(
        f"❌ Template not found: {TEMPLATE_PATH}"
    )

template_gray = cv2.cvtColor(
    template_bgr,
    cv2.COLOR_BGR2GRAY
)


# CREATE LR TEMPLATE
template_blur = cv2.GaussianBlur(
    template_gray,
    (5, 5),
    0
)

template_lr = cv2.resize(
    template_blur,
    (LR_SIZE, LR_SIZE),
    interpolation=cv2.INTER_AREA
)


# TEMPLATE TENSOR
template_tensor = torch.from_numpy(
    template_lr / 255.
).float()[None, None].to(DEVICE)


# TEMPLATE FEATURES
with torch.no_grad():

    template_data = superpoint({
        'image': template_tensor
    })


# FIX TYPES
template_desc = ensure_tensor(
    template_data['descriptors']
)

template_kpts = ensure_tensor(
    template_data['keypoints']
)

template_scores = ensure_tensor(
    template_data['scores']
)


# ADD BATCH DIMENSIONS
if len(template_desc.shape) == 2:
    template_desc = template_desc.unsqueeze(0)

if len(template_kpts.shape) == 2:
    template_kpts = template_kpts.unsqueeze(0)

if len(template_scores.shape) == 1:
    template_scores = template_scores.unsqueeze(0)


# MOVE TO DEVICE
template_desc = template_desc.to(DEVICE)
template_kpts = template_kpts.to(DEVICE)
template_scores = template_scores.to(DEVICE)

print("✅ Template Features Loaded")


# VIDEO SETUP
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise IOError(
        f"❌ Cannot open video: {VIDEO_PATH}"
    )

fps = int(cap.get(cv2.CAP_PROP_FPS))

orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

scale = RESIZE_WIDTH / orig_w

resize_h = int(orig_h * scale)

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*'mp4v'),
    fps,
    (RESIZE_WIDTH, resize_h)
)

print(f"✅ Video Loaded | Frames: {total_frames}")


# VARIABLES
tracker = None
detected = False

comparison_saved = False

frame_count = 0
max_matches = 0


# PROGRESS BAR
pbar = tqdm(
    total=total_frames,
    desc="SuperGlue Processing"
)


# MAIN LOOP
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    
    # RESIZE FRAME 
    frame = cv2.resize(
        frame,
        (RESIZE_WIDTH, resize_h)
    )

    display = frame.copy()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    
    # TRACKING MODE
    if detected:

        success, bbox = tracker.update(frame)

        if success:

            x, y, wb, hb = map(int, bbox)

            cv2.rectangle(
                display,
                (x, y),
                (x + wb, y + hb),
                (0, 255, 0),
                1
            )

            cv2.putText(
                display,
                "TRACKING",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                1
            )

        else:

            print(
                f"\n⚠️ Tracker Lost "
                f"at frame {frame_count}"
            )

            detected = False

    
    # DETECTION MODE
    else:

        if frame_count % SKIP_FRAMES != 0:

            out.write(display)

            pbar.update(1)

            continue

        
        # FRAME TENSOR
        frame_tensor = torch.from_numpy(
            gray / 255.
        ).float()[None, None].to(DEVICE)

        
        # SUPERPOINT FEATURES
        with torch.no_grad():

            frame_data = superpoint({
                'image': frame_tensor
            })

        
        # FIX TYPES
        frame_desc = ensure_tensor(
            frame_data['descriptors']
        )

        frame_kpts = ensure_tensor(
            frame_data['keypoints']
        )

        frame_scores = ensure_tensor(
            frame_data['scores']
        )

        
        # ADD BATCH DIMENSIONS
        if len(frame_desc.shape) == 2:
            frame_desc = frame_desc.unsqueeze(0)

        if len(frame_kpts.shape) == 2:
            frame_kpts = frame_kpts.unsqueeze(0)

        if len(frame_scores.shape) == 1:
            frame_scores = frame_scores.unsqueeze(0)

        
        # MOVE TO DEVICE
        frame_desc = frame_desc.to(DEVICE)
        frame_kpts = frame_kpts.to(DEVICE)
        frame_scores = frame_scores.to(DEVICE)

        
        # SUPERGLUE INPUT
        data = {
            'descriptors0': template_desc,
            'keypoints0': template_kpts,
            'scores0': template_scores,

            'descriptors1': frame_desc,
            'keypoints1': frame_kpts,
            'scores1': frame_scores,

            'image0': template_tensor,
            'image1': frame_tensor,
        }

        
        # SUPERGLUE MATCHING
        with torch.no_grad():

            pred = superglue(data)

        matches0 = pred['matches0'][0].cpu().numpy()

        num_matches = int(
            (matches0 > -1).sum()
        )

        if num_matches > max_matches:
            max_matches = num_matches

        
        # SHOW MATCH COUNT
        cv2.putText(
            display,
            f"Matches: {num_matches}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            1
        )

        
        # DETECTION SUCCESS
        if num_matches >= MIN_MATCHES:

            valid = matches0 > -1

            mkpts0 = template_kpts[0][valid] \
                .cpu().numpy()

            mkpts1 = frame_kpts[0][
                matches0[valid]
            ].cpu().numpy()

           
            # HOMOGRAPHY
            H, mask = cv2.findHomography(
                mkpts0,
                mkpts1,
                cv2.RANSAC,
                5.0
            )

            if H is not None:

               
                # USE MATCHED KEYPOINTS DIRECTLY
                matched_pts = mkpts1.astype(np.int32)

                # Convex hull around matched points
                hull = cv2.convexHull(matched_pts)

                # Draw hull
                cv2.polylines(
                    display,
                    [hull],
                    True,
                    (0, 255, 0),
                    3
                )

               
                # BOUNDING RECTANGLE FROM HULL
                x, y, wb, hb = cv2.boundingRect(hull)

               
                # SMART EXPANSION
                expand_x = int(wb * 0.35)
                expand_y = int(hb * 0.35)

                x = max(0, x - expand_x)
                y = max(0, y - expand_y)

                wb = min(
                    frame.shape[1] - x,
                    wb + expand_x * 2
                )

                hb = min(
                    frame.shape[0] - y,
                    hb + expand_y * 2
                )

               
                # DRAW FINAL RECTANGLE
                cv2.rectangle(
                    display,
                    (x, y),
                    (x + wb, y + hb),
                    (255, 0, 0),
                    2
                )

               
                # START TRACKER
                tracker = cv2.TrackerCSRT_create()

                tracker.init(
                    frame,
                    (x, y, wb, hb)
                )

                detected = True

                print(
                    f"\n🎉 DETECTED "
                    f"at frame {frame_count}"
                    f" | Matches: {num_matches}"
                )

               
                # SAVE COMPARISON IMAGE
                if not comparison_saved:

                    
                    # DETECTED INSTANCE
                    detected_instance = frame[
                        max(0, y):
                        min(frame.shape[0], y + hb),

                        max(0, x):
                        min(frame.shape[1], x + wb)
                    ]

                    
                    # RESIZE DETECTED INSTANCE
                    detected_instance = cv2.resize(
                        detected_instance,
                        (256, 256)
                    )

                    
                    # SEED LR VISUAL
                    seed_vis = cv2.cvtColor(
                        template_lr,
                        cv2.COLOR_GRAY2BGR
                    )

                    seed_vis = cv2.resize(
                        seed_vis,
                        (256, 256)
                    )

                    
                    # LABELS
                    cv2.putText(
                        seed_vis,
                        "Seed LR",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        1
                    )

                    cv2.putText(
                        detected_instance,
                        "Detected Instance",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        1
                    )

                    
                    # COLLAGE
                    comparison = np.hstack([
                        seed_vis,
                        detected_instance
                    ])

                    
                    # SAVE IMAGE
                    cv2.imwrite(
                        COMPARISON_IMAGE,
                        comparison
                    )

                    comparison_saved = True

    
    # WRITE OUTPUT FRAME   
    out.write(display)

    pbar.update(1)


# CLEANUP
pbar.close()
cap.release()
out.release()
print("\n🎉 PROCESSING COMPLETED!")
print(f"✅ Best Matches: {max_matches}")
print(f"✅ Output Video: {OUTPUT_VIDEO}")
print(f"✅ Comparison Image: {COMPARISON_IMAGE}")