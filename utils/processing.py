import numpy as np
import cv2

def process_outputs(outputs, threshold=0.5):
    instances = outputs["instances"]

    # Convert to CPU
    scores = instances.scores.cpu().numpy()
    masks = instances.pred_masks.cpu().numpy()
    classes = instances.pred_classes.cpu().numpy()

    # 🔥 Apply confidence filtering
    keep = scores > threshold

    masks = masks[keep]
    classes = classes[keep]
    scores = scores[keep]

    label_names = {
        0: "Fiber",
        1: "Film",
        2: "Fragment",
        3: "Pellet"
    }

    counts = {}
    total_area = 0

    for i in range(len(masks)):
        label = label_names.get(classes[i], "Unknown")
        counts[label] = counts.get(label, 0) + 1

        area = masks[i].sum()
        total_area += area

    return masks, classes, counts, total_area


# 🎨 Better visualization (consistent colors per class)
def draw_masks(image, masks, classes=None):
    overlay = image.copy()

    # Fixed colors for consistency
    class_colors = {
        0: (255, 0, 0),     # Fiber - Blue
        1: (0, 255, 0),     # Film - Green
        2: (0, 0, 255),     # Fragment - Red
        3: (255, 255, 0)    # Pellet - Cyan
    }

    for i, mask in enumerate(masks):
        if classes is not None:
            color = class_colors.get(classes[i], (255, 255, 255))
        else:
            color = np.random.randint(0, 255, (3,))

        overlay[mask == 1] = color

    return cv2.addWeighted(image, 0.6, overlay, 0.4, 0)


def get_pollution_level(total_count, total_area):
    score = total_count + (total_area / 1000)

    if score <= 15:
        return "🟢 Low"
    elif score <= 50:
        return "🟡 Medium"
    else:
        return "🔴 High"
    

def draw_labels(image, masks, classes):
    label_names = {
        0: "Fiber",
        1: "Film",
        2: "Fragment",
        3: "Pellet"
    }

    for i, mask in enumerate(masks):
        y, x = np.where(mask == 1)

        if len(x) == 0 or len(y) == 0:
            continue

        # Get top-left point
        x_min = int(np.min(x))
        y_min = int(np.min(y))

        label = label_names.get(classes[i], "Unknown")

        # Draw label text
        cv2.putText(
            image,
            label,
            (x_min, y_min - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

    return image