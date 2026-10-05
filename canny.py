import cv2
import numpy as np
import os


def CannyEdgeDetection(image, low_threshold, high_threshold):
    """
    Perform Canny edge detection on an image.

    Parameters:
    - image: numpy.ndarray, input image.
    - low_threshold: int, lower threshold for the hysteresis procedure.
    - high_threshold: int, upper threshold for the hysteresis procedure.
    - low_threshold: int, lower threshold for the hysteresis procedure.
    - high_threshold: int, upper threshold for the hysteresis procedure.

    Returns:
    - edges: numpy.ndarray, binary image with detected edges.
    """
    # Read the image
    
    if image is None:
        raise ValueError("Input image is None.")
    
    # Apply Canny edge detection
    edges = cv2.Canny(image, low_threshold, high_threshold)
    
    return edges

def preprocess_channel(channel):
    """
    Boost local contrast then blur a single 8-bit channel, so the blur
    suppresses noise amplified by the contrast boost.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(channel)
    return cv2.GaussianBlur(enhanced, (5, 5), 0)

def image_preprocessing(image):
    """
    Preprocess the image by converting it to grayscale and applying Gaussian blur.

    Parameters:
    - image: numpy.ndarray, input image.

    Returns:
    - preprocessed_image: numpy.ndarray, preprocessed image.
    """
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return preprocess_channel(gray_image)

def main():
    # Load the image
    

    camera = cv2.VideoCapture(1)  # Use the default camera (0)
    if not camera.isOpened():
        print("Error: Could not open camera.")
        return
    cv2.waitKey(1000)  # Wait for the camera to warm up

    success, image = camera.read()
    if not success:
        print("Error: Could not read image from camera.")
        return
    else:
        print("Image captured successfully.")
    camera.release()
    cv2.destroyAllWindows()
    
    # Preprocess the image
    preprocessed_image = image_preprocessing(image)

    # Set thresholds for Canny edge detection
    v = np.median(preprocessed_image)
    low_threshold = int(max(0, 0.65 * v))
    high_threshold = int(min(255, 1.3 * v))

    print(f"[debug] median={v:.1f} low_threshold={low_threshold} high_threshold={high_threshold}")

    # Perform Canny edge detection
    edges = CannyEdgeDetection(preprocessed_image, low_threshold, high_threshold)
    print(f"[debug] edge pixel count={cv2.countNonZero(edges)}")

    output_image, objects = detect_objects(image, edges)
    for obj in objects:
        print(f"area={int(obj['area'])}px, center={obj['center']}")

    # Save intermediate stages to disk so they can be inspected without a display
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "canny")
    os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(os.path.join(out_dir, "1_original.png"), image)
    cv2.imwrite(os.path.join(out_dir, "2_preprocessed.png"), preprocessed_image)
    cv2.imwrite(os.path.join(out_dir, "3_edges.png"), edges)
    cv2.imwrite(os.path.join(out_dir, "4_output.png"), output_image)
    print(f"[debug] wrote 1..4 PNGs to {out_dir}")

    # Display the results
    cv2.imshow('Original Image', image)
    cv2.imshow('Edges', edges)
    cv2.imshow('Output Image', output_image)
    cv2.waitKey(10000)  # Wait for 10 seconds before closing the windows
    cv2.destroyAllWindows()
    
def region_contrast(image, laplacian, contour, ring=15):
    """
    Measure how much a contour's interior differs in color and texture from the
    band of pixels just outside it (0 = blends into the background, 1 = stands out).

    A genuine object boundary should separate distinct color/texture on either
    side; a spurious edge (noise, shadow, texture within a flat surface) usually
    doesn't.
    """
    h, w = image.shape[:2]
    mask_in = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask_in, [contour], -1, 255, -1)

    kernel = np.ones((ring, ring), np.uint8)
    mask_out = cv2.bitwise_and(cv2.dilate(mask_in, kernel), cv2.bitwise_not(mask_in))
    if cv2.countNonZero(mask_out) == 0:
        return 0.0

    color_in = np.array(cv2.mean(image, mask=mask_in)[:3])
    color_out = np.array(cv2.mean(image, mask=mask_out)[:3])
    color_diff = np.linalg.norm(color_in - color_out) / np.sqrt(3 * 255 ** 2)

    texture_in = cv2.meanStdDev(laplacian, mask=mask_in)[1][0][0]
    texture_out = cv2.meanStdDev(laplacian, mask=mask_out)[1][0][0]
    texture_diff = abs(texture_in - texture_out) / 50.0  # empirical scale for 8-bit gradients

    return float(np.clip(0.5 * color_diff + 0.5 * texture_diff, 0.0, 1.0))

def local_tangent(edges, start, steps=15):
    """
    Walk `steps` pixels along the edge fragment from `start` (an endpoint)
    and return the unit vector pointing from `start` into the fragment -
    i.e. the direction the curve is "coming from" at that endpoint.
    """
    h, w = edges.shape
    visited = {start}
    current = start
    path = [start]
    for _ in range(steps):
        x, y = current
        found = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and edges[ny, nx] > 0 and (nx, ny) not in visited:
                    found = (nx, ny)
                    break
            if found:
                break
        if found is None:
            break
        current = found
        visited.add(current)
        path.append(current)
    if len(path) < 3:
        return None
    vec = np.array(path[-1], dtype=np.float64) - np.array(path[0], dtype=np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else None

def close_edge_gaps(edges, max_gap=150, max_angle_deg=55):
    """
    Bridge breaks in the outline (e.g. a finger covering part of an
    object's edge) by finding endpoints of broken edge segments - pixels
    with exactly one neighbouring edge pixel - and connecting each to the
    nearest OTHER endpoint within `max_gap` pixels whose local curve
    direction is a plausible continuation (within `max_angle_deg` of a
    straight extrapolation from both ends).

    The direction check is what makes it safe to use a large max_gap: two
    fragments that are merely close (e.g. a finger's outline passing near
    the object's edge) are rejected unless they're also heading toward each
    other, so this can't chain-react into swallowing an unrelated touching
    object the way an undirected proximity/convex-hull merge would - it
    only patches gaps that look like the object's own broken boundary.
    """
    padded = cv2.copyMakeBorder(edges, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    binary = (padded > 0).astype(np.uint8)
    neighbor_count = cv2.filter2D(binary, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]))
    endpoint_mask = (binary == 1) & (neighbor_count == 1)
    ys, xs = np.nonzero(endpoint_mask)
    pts = np.column_stack((xs, ys)).astype(np.float64) - 1  # back to unpadded coords
    tangents = [local_tangent(edges, (int(x), int(y))) for x, y in pts]

    cos_thresh = np.cos(np.radians(max_angle_deg))
    bridged = edges.copy()
    used = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        if used[i] or tangents[i] is None:
            continue
        best_j, best_dist = -1, np.inf
        for j in range(len(pts)):
            if j == i or used[j] or tangents[j] is None:
                continue
            delta = pts[j] - pts[i]
            dist = np.linalg.norm(delta)
            if dist > max_gap or dist >= best_dist:
                continue
            direction = delta / dist
            # Extrapolated direction leaving each endpoint is the reverse of
            # its inward tangent (which points from the endpoint into its
            # own fragment); both ends must plausibly aim at each other.
            if np.dot(-tangents[i], direction) < cos_thresh:
                continue
            if np.dot(-tangents[j], -direction) < cos_thresh:
                continue
            best_j, best_dist = j, dist
        if best_j >= 0:
            p1 = (int(pts[i][0]), int(pts[i][1]))
            p2 = (int(pts[best_j][0]), int(pts[best_j][1]))
            cv2.line(bridged, p1, p2, 255, 1)
            used[i] = used[best_j] = True
    return bridged

def remove_short_fragments(edges, min_length=20):
    """
    Drop connected edge fragments shorter than `min_length` pixels.

    Real object boundaries trace out long curves; single-pixel lighting
    noise and skin-texture/wrinkle edges tend to be short, disconnected
    blobs. Removing those before gap-bridging stops them from being
    (wrongly) linked into the main contour and keeps the edge map cleaner
    going into findContours.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    cleaned = np.zeros_like(edges)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_length:
            cleaned[labels == label] = 255
    return cleaned

def detect_objects(image, edges, min_area=500, main_only=True, max_gap=150, min_fragment_length=20):
    """
    Detect objects from the edge map and annotate them on a copy of the image.

    Parameters:
    - image: numpy.ndarray, original BGR image to draw on.
    - edges: numpy.ndarray, single-channel binary image with detected edges.
    - min_area: int, minimum contour area (in pixels) to count as an object.
    - main_only: bool, keep only the largest contour (the main object).
    - max_gap: int, max pixel distance across which a broken outline is
      bridged (see close_edge_gaps).
    - min_fragment_length: int, drop edge fragments shorter than this many
      pixels before bridging/closing (see remove_short_fragments).

    Returns:
    - output: numpy.ndarray, copy of the image with contours and labels drawn.
    - objects: list of dict, detected objects with their properties.
    """
    edges = remove_short_fragments(edges, min_length=min_fragment_length)
    bridged = close_edge_gaps(edges, max_gap=max_gap)

    # Dilate first to thicken thin/broken Canny lines, then close to bridge
    # any remaining tiny gaps so the outline forms one continuous loop
    # instead of scattered fragments (open curves enclose ~0 area, so
    # they'd otherwise get filtered out by min_area even when the real
    # boundary was detected).
    dilated = cv2.dilate(bridged, np.ones((3, 3), np.uint8), iterations=1)
    kernel = np.ones((9, 9), np.uint8)
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours)

    h, w = edges.shape
    centre = np.array([w / 2, h / 2])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    def score(c):
        M = cv2.moments(c)
        if M["m00"] == 0:
            return -1
        cxy = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        dist = np.linalg.norm(cxy - centre) / np.linalg.norm(centre)  # 0 = centre, ~1 = corner
        contrast = region_contrast(image, laplacian, c)  # 1 = stands out from surroundings, 0 = blends in
        return cv2.contourArea(c) * (1 - dist) * contrast

    print(f"[debug] {len(contours)} contours after gap-bridging and closing")
    if contours:
        scored = sorted(((score(c), cv2.contourArea(c)) for c in contours), reverse=True)
        for s, a in scored[:5]:
            print(f"[debug]   score={s:.1f} area={a:.0f}")

    if main_only and contours:
        contours = [max(contours, key=score)]

    output = image.copy()
    objects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue

        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        x, y, w, h = cv2.boundingRect(c)

        M = cv2.moments(c)
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        objects.append({"contour": c, "area": area,
                        "bbox": (x, y, w, h), "center": (cx, cy)})

        cv2.drawContours(output, [c], -1, (0, 255, 0), 2)
        cv2.putText(output, f"{int(area)}px", (x, max(y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    return output, objects

if __name__ == "__main__":
    main()