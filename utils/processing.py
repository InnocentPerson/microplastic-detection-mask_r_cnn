import numpy as np
import cv2

def process_outputs(outputs):
    instances = outputs["instances"]

    masks = instances.pred_masks.cpu().numpy()
    classes = instances.pred_classes.cpu().numpy()

    label_names = {
        0: "Fiber",
        1: "Film",
        2: "Fragment",
        3: "Pellet"
    }

    counts = {}
    total_area = 0

    for i in range(len(masks)):
        label = label_names[classes[i]]
        counts[label] = counts.get(label, 0) + 1

        area = masks[i].sum()
        total_area += area

    return masks, classes, counts, total_area


def draw_masks(image, masks):
    overlay = image.copy()

    for mask in masks:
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