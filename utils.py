from inference_sdk import InferenceHTTPClient
import cv2
import os
import json
import math
import numpy as np
import trimesh
from trimesh.creation import box
from trimesh.transformations import rotation_matrix
import manifold3d
import PIL.Image as PILImage
from tqdm import tqdm


image_path = ""
final_prediction = []
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="QFsh3LL5uFtkMHKrLf7V"
)

IMG_W = None
IMG_H = None
MODEL_ID = "cubicasa5k-2-qpmsa/3"
ROOM_MODEL_ID = "room-segmentation-o7iga/4"
TILE_SIZE = 640          # Size of each tile sent to the model
OVERLAP = 0.2            # 20% overlap to avoid cutting objects
TEMP_TILE_PATH = "./public/temp/temp_tile"
# os.makedirs(TEMP_TILE_PATH, exist_ok=True)
SCALE_PER = 150

# Colors for classes
CLASS_COLORS = {
    # "door": (0, 255, 0),      # Green
    # "window": (255, 0, 0),    # Blue
    # "wall": (0, 0, 255),      # Red
    "room": (255, 255, 0)     # Cyan (if rooms are detected)
}

OUTPUT_GLTF = "static/models/floorplan_scene.glb"
METERS_PER_PIXEL = 0.01
SCENE_SCALE = 3.0
# Wall height (meters)
WALL_HEIGHT_M = 3.0
# Default wall thickness (meters)
WALL_THICKNESS_M = 0.2

# Door & window depth (how far they sit inside the wall) and heights
DOOR_HEIGHT_M = 2.1
WINDOW_HEIGHT_M = 1.2
DOOR_DEPTH_M = 0.05
WINDOW_DEPTH_M = 0.05

# Colors as RGB 0..255. trimesh expects 0..255 color when assigned to visual.
COLORS = {
    "wall": [200, 200, 200, 255],
    "door": [50, 180, 50, 255],
    "window": [50, 100, 200, 180],
    "room": [255, 255, 0, 0],
    "floor": [230, 230, 200, 150]
}

def tile_inference(image_path):
    resized = False
    img = cv2.imread(image_path)
    H, W = img.shape[:2]
    orig_W = W
    orig_H = H

    if img.shape[0] < 1000:
      W = int(img.shape[0] * SCALE_PER / 100)
      resized = True
    if img.shape[1] < 1000:
      H = int(img.shape[1] * SCALE_PER / 100)
      resized = True

    if resized:
      img = cv2.resize(img, (W, H))

    step_x = int(TILE_SIZE * (1 - OVERLAP))
    step_y = int(TILE_SIZE * (1 - OVERLAP))

    all_preds = []
    img_index = 0
    for y in range(0, H, step_y):
        for x in range(0, W, step_x):
            tile = img[y:y+TILE_SIZE, x:x+TILE_SIZE]
            if tile.size == 0:
                continue

            cv2.imwrite(f"{TEMP_TILE_PATH}_{img_index}.png", tile)

            result = CLIENT.infer(f"{TEMP_TILE_PATH}_{img_index}.png", model_id=MODEL_ID)
            result_room = CLIENT.infer(f"{TEMP_TILE_PATH}_{img_index}.png", model_id=ROOM_MODEL_ID)
            img_index += 1

            for pred in result_room["predictions"]:
              if pred["class"] == "room":
                pred["x"] += x
                pred["y"] += y
                all_preds.append(pred)

            for pred in result["predictions"]:
                # Shift prediction center coordinates back to original image
                pred["x"] += x
                pred["y"] += y
                all_preds.append(pred)

    return all_preds, img, orig_H, orig_W

def draw_predictions(image, predictions):
    for pred in predictions:
        x_center, y_center = pred["x"], pred["y"]
        w, h = pred["width"], pred["height"]
        label = pred["class"]

        # Convert to top-left and bottom-right coords
        x1 = int(x_center - w / 2)
        y1 = int(y_center - h / 2)
        x2 = int(x_center + w / 2)
        y2 = int(y_center + h / 2)

        # testing rooms
        if label == "room":
          color = (255, 255, 0)
          cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
          cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        # color = CLASS_COLORS.get(label, (255, 255, 255))  # Default white

        # cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        # cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return image

def generate_predictions(file_path):
    global final_prediction, image_path
    image_path = file_path
    predictions, original_img, H, W = tile_inference(image_path)
    final_prediction = predictions
    print(f"Total predictions: {len(predictions)}")

    marked_img = draw_predictions(original_img, predictions)
    marked_img = cv2.resize(marked_img, (W, H))
    cv2.imwrite("public/detections_tiled.png", marked_img)
    print("Saved: detections_tiled.png")
    with open("detections.json", 'w') as f:
        json.dump(final_prediction, f)


def cxcywh_to_xyxy(pred):
    """Convert center-based box to (x1, y1, x2, y2)."""
    cx, cy, w, h = pred["x"], pred["y"], pred["width"], pred["height"]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return x1, y1, x2, y2


def pixel_to_world(pt):
    """Convert (x, y) pixel to world (x, y) meters. Also flip Y so +Y is forward.
    We map image coords top-left origin (0,0) to world with origin at image
    top-left; z is up.
    """
    x_px, y_px = pt
    return (x_px * METERS_PER_PIXEL, -y_px * METERS_PER_PIXEL)

def create_box(center, size):
    mesh = box(extents=size)
    mesh.apply_translation(center)
    return mesh


def createScene():
    global scene
    scene = trimesh.Scene()

def createFloor():
    global IMG_W, IMG_H, scene
    try:
        img = PILImage.open(image_path)
        img_w, img_h = img.size
        IMG_W = img_w
        IMG_H = img_h
        # This is the world size
        floor_w_m = img_w * METERS_PER_PIXEL * SCENE_SCALE
        floor_h_m = img_h * METERS_PER_PIXEL * SCENE_SCALE
        floor = box(extents=(floor_w_m, floor_h_m, 0.01))
        floor.apply_translation((0, 0, -0.005))
        floor.visual.vertex_colors = COLORS['floor']
        scene.add_geometry(floor, node_name='floor')
    except Exception:
        pass

def generate3D(detections):
    for i, pred in tqdm(enumerate(detections)):
        cls = pred.get('class', 'unknown')
        x1, y1, x2, y2 = cxcywh_to_xyxy(pred)
        cx_px = ((x1 + x2) / 2.0) - IMG_W / 2
        cy_px = ((y1 + y2) / 2.0) - IMG_H / 2

        w_px = abs(x2 - x1)
        h_px = abs(y2 - y1)
        # convert to meters
        cx_m, cy_m = pixel_to_world((cx_px, cy_px))
        # This is an attempt to make the 3D image clean and enlarged.
        cx_m *= SCENE_SCALE
        cy_m *= SCENE_SCALE
        w_m = w_px * METERS_PER_PIXEL * SCENE_SCALE
        h_m = h_px * METERS_PER_PIXEL * SCENE_SCALE

        if cls == "wall":
            length = max(w_m, h_m)

            # Determine wall extents and angle in one go
            if w_m >= h_m:
                extents = (length, WALL_THICKNESS_M, WALL_HEIGHT_M)
                wall_angle = 0
            else:
                extents = (WALL_THICKNESS_M, length, WALL_HEIGHT_M)
                wall_angle = np.pi / 2.0

            mesh = box(extents=extents)
            # The wall is initially centered at (0,0) and then translated to its world coordinates
            mesh.apply_translation((cx_m, cy_m, WALL_HEIGHT_M / 2.0))

            for other_pred in detections:
                other_cls = other_pred.get('class', 'unknown')
                if other_cls in ["door", "window"]:
                    ox1, oy1, ox2, oy2 = cxcywh_to_xyxy(other_pred)
                    ocx_px = ((ox1 + ox2) / 2.0) - IMG_W / 2
                    ocy_px = ((oy1 + oy2) / 2.0) - IMG_H / 2

                    ocx_m, ocy_m = pixel_to_world((ocx_px, ocy_px))
                    ocx_m *= SCENE_SCALE
                    ocy_m *= SCENE_SCALE

                    # Check if the object is close to the current wall
                    # This is a simple proximity check, more advanced collision checks could be used
                    if np.linalg.norm(np.array([cx_m, cy_m]) - np.array([ocx_m, ocy_m])) < max(length, WALL_THICKNESS_M):
                        ow_m = abs(ox2 - ox1) * METERS_PER_PIXEL * SCENE_SCALE
                        oh_m = abs(oy2 - oy1) * METERS_PER_PIXEL * SCENE_SCALE

                        if other_cls == "door":
                            cut_height = DOOR_HEIGHT_M
                            cut_z = cut_height / 2.0
                        else: # window
                            cut_height = WINDOW_HEIGHT_M
                            cut_z = 1.0 + cut_height / 2.0

                        cut_depth = WALL_THICKNESS_M + 0.1 # Over-size the cutting box for a clean cut

                        # Determine which dimension corresponds to the opening's width based on the wall angle
                        # For a horizontal wall (angle=0), the width is the detection's X extent
                        if abs(w_m) >= abs(h_m): # Horizontal wall
                            cut_width = ow_m
                            cut_extents = (cut_width, cut_depth, cut_height)
                        # For a vertical wall (angle=pi/2), the width is the detection's Y extent
                        else: # Vertical wall
                            cut_width = oh_m
                            cut_extents = (cut_depth, cut_width, cut_height)

                        # Create the cut box at the origin
                        cut_box = box(extents=cut_extents)

                        # Now, translate it to its world position.
                        cut_box.apply_translation((ocx_m, ocy_m, cut_z))

                        try:
                            # The boolean difference is now applied with a correctly sized and positioned cutter
                            mesh = mesh.difference(cut_box, engine="manifold")
                        except Exception as e:
                            print(f"Boolean difference failed for {other_cls} at ({ocx_m}, {ocy_m}): {e}")

            mesh.visual.vertex_colors = COLORS['wall']
            scene.add_geometry(mesh, node_name=f'wall_{i}')

        elif cls == "door":
            door_width = max(w_m, h_m)
            door_height = DOOR_HEIGHT_M
            depth = DOOR_DEPTH_M
            extents = (door_width, depth, door_height)
            mesh = box(extents=extents)

            if h_m > w_m:
                mesh.apply_transform(rotation_matrix(np.pi / 2, [0, 0, 1]))
                # doors sit flush with wall surface: put center at z = door_height/2
            mesh.apply_translation((cx_m, cy_m, door_height / 2.0))
            mesh.visual.vertex_colors = COLORS['door']
            scene.add_geometry(mesh, node_name=f'door_{i}')

        elif cls == "window":
            window_width = max(w_m, h_m)
            window_height = WINDOW_HEIGHT_M
            depth = WINDOW_DEPTH_M
            extents = (window_width, depth, window_height)
            mesh = box(extents=extents)

            if h_m > w_m:
                mesh.apply_transform(rotation_matrix(np.pi / 2, [0, 0, 1]))
                # position windows a little higher on wall (e.g., 1.0m above ground)
            z_center = 1.0 + window_height / 2.0
            mesh.apply_translation((cx_m, cy_m, z_center))
            mesh.visual.vertex_colors = COLORS['window']
            scene.add_geometry(mesh, node_name=f'window_{i}')

        elif cls == "room":
            floor_thickness = 0.008
            extents = (w_m, h_m, floor_thickness)
            mesh = box(extents=extents)
            mesh.apply_translation((cx_m, cy_m, -floor_thickness / 2.0 + 0.001))
            mesh.visual.vertex_colors = COLORS['room']
            scene.add_geometry(mesh, node_name=f'room_{i}')

        else:
            extents = (w_m if w_m>0 else 0.1, h_m if h_m>0 else 0.1, 0.1)
            mesh = box(extents=extents)
            mesh.apply_translation((cx_m, cy_m, 0.05))
            mesh.visual.vertex_colors = [255, 100, 100, 255]
            scene.add_geometry(mesh, node_name=f'obj_{i}')


    print(f"Scene has {len(scene.geometry)} geometries.")

    try:
        glb = scene.export(file_type='glb')
        with open(OUTPUT_GLTF, 'wb') as f:
            f.write(glb)
        print(f"Exported scene to {OUTPUT_GLTF}")
    except Exception as e:
        print("Export failed:", e)
        # fallback: export to obj (may lose per-mesh colors)
        try:
            scene.export('static/models/floorplan_scene.obj')
            print("Exported fallback OBJ: floorplan_scene.obj")
        except Exception as e2:
            print("OBJ export also failed:", e2)