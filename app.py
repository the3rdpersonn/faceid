from tkinter import *
from pathlib import Path
from datetime import datetime as dt
from math import hypot
from queue import Queue, Empty
from threading import Lock, Thread

import cv2
import numpy as np
from cam_input import *
from preprocessing import ARCFACE_SIZE, ARCFACE_TARGETS
from scan import ScanView

script_path = Path(__file__).resolve()
project_dir = script_path.parent
input_dir = project_dir / "kepek/landmarking test2/nyers"
# path type object. resolve() ->absolute path - the complete location of the script
# parent: the code + "kepek/test2/nyers" joins folder with the input folder
# advantage: this stays relative to the scripts location, regardless where i run it from.
input_dir.mkdir(parents=True, exist_ok=True) #in case thee folder path is incomplete, it creates missing folders


window = Tk() #initiates the window
window.title("Face processing")
window.geometry("1280x800")
window.minsize(640, 480)

DETECTION_SHOWCASE = "Detection Showcase"
PREPROCESSING_SHOWCASE = "Preprocessing Showcase"
SCAN = "Scan"
GOLD = (91, 198, 255)
CYAN = (238, 236, 99)

mode_bar = Frame(window)
mode_bar.pack(fill=X)
mode_heading = Label(mode_bar, text=DETECTION_SHOWCASE,
                     font=("Segoe UI", 18, "bold"), anchor="w")
mode_heading.pack(side=LEFT, padx=12, pady=5)
mode_controls = Frame(mode_bar)
mode_controls.pack(side=RIGHT, padx=8, pady=5)

befoglalo = Frame(window)
for index in range(2):
    befoglalo.grid_rowconfigure(index, weight=1, uniform="image_rows")
    befoglalo.grid_columnconfigure(index, weight=1, uniform="image_columns")


def show_image(label, image):
    # keep the original pixels; resizing here is for display only.
    label.source_image = image
    width = label.winfo_width() - 8
    height = label.winfo_height() - 8
    limit = getattr(label, "display_limit", None)
    if limit is not None:
        width = min(width, limit[0])
        height = min(height, limit[1])
    if width <= 0 or height <= 0:
        return # the configure event will draw once the panel has a size.

    image_height, image_width = image.shape[:2]
    # use the smaller scale so the complete image fits inside the panel
    width_scale = width / image_width
    height_scale = height / image_height
    scale = min(width_scale, height_scale)
    scaled_width = int(image_width * scale)
    scaled_height = int(image_height * scale)
    display_width = max(1, scaled_width)
    display_height = max(1, scaled_height)
    display_size = (display_width, display_height)

    interpolation = cv2.INTER_LINEAR
    if scale < 1:
        interpolation = cv2.INTER_AREA
    display_image = cv2.resize(image, display_size, interpolation=interpolation)
    border = getattr(label, "image_border", None)
    if border is not None:
        # add the border to the displayed copy after resizing the clean pixels
        display_image = cv2.copyMakeBorder(display_image, 2, 2, 2, 2,
                                           cv2.BORDER_CONSTANT, value=border)
    # encode the display pixels as png bytes that tkinter can read
    _, png_data = cv2.imencode(".png", display_image)
    png_bytes = png_data.tobytes()
    photo = PhotoImage(data=png_bytes)
    label.configure(image=photo, text="")
    label.image = photo # tkinter needs a python reference to keep the image alive.


def create_image_box(parent, title, row, column, border=None):
    panel = Frame(parent, bd=1, relief=SOLID)
    panel.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
    panel.grid_propagate(False) # image dimensions must not change the grid sizes.
    panel.grid_columnconfigure(0, weight=1)
    panel.grid_rowconfigure(1, weight=1)
    Label(panel, text=title).grid(row=0, column=0, sticky="ew", pady=4)
    label = Label(panel, text="", bg="#eeeeee",
                  width=1, height=1)
    label.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 4))
    label.source_image = None
    label.image = None
    label.image_border = border

    def redraw(event):
        if label.source_image is not None:
            show_image(label, label.source_image)

    # redraw the stored image whenever this panel changes size
    label.bind("<Configure>", redraw)
    return label


# draw the preprocessing illustrations using the same targets as the recognizer
def draw_target_points(image, scale, offset, show_numbers=False):
    # draw the same five points that the alignment function uses
    offset_x, offset_y = offset
    for index, (x, y) in enumerate(ARCFACE_TARGETS):
        target_x = round(x * scale + offset_x)
        target_y = round(y * scale + offset_y)
        target = (target_x, target_y)
        cv2.drawMarker(image, target, GOLD, cv2.MARKER_CROSS, 11, 2)
        if show_numbers:
            number_position = (target_x + 9, target_y - 5)
            cv2.putText(image, str(index), number_position,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 232, 235), 1,
                        cv2.LINE_AA)


def draw_arcface_template():
    # the outline is a drawing for orientation, and the points are the real template
    scale = 3
    side = ARCFACE_SIZE * scale
    template = np.full((side, side, 3), (39, 35, 33), dtype=np.uint8)
    face_center = (56 * scale, 62 * scale)
    face_axes = (37 * scale, 44 * scale)
    cv2.ellipse(template, face_center, face_axes, 0, 0, 360, (153, 147, 137), 2,
                cv2.LINE_AA)
    draw_target_points(template, scale, (0, 0), show_numbers=True)
    return template


def draw_alignment_steps(original_image, landmarks, matrix):
    # use one canvas and one anchor so the rotation and scale views are comparable
    width = 360
    height = 288
    canvas_size = (width, height)
    canvas_center = np.array([width / 2, height / 2])
    points = []
    for landmark in landmarks:
        points.append(landmark[:2])
    source_points = np.array(points, dtype=np.float64)
    source_center = source_points.mean(axis=0)

    # the two columns of the fitted matrix already contain the uniform scale
    rotation_and_scale = matrix[:, :2]
    scale = hypot(matrix[0, 0], matrix[1, 0])
    rotation = rotation_and_scale / scale
    rotation_shift = canvas_center - rotation @ source_center
    rotation_matrix = np.column_stack((rotation, rotation_shift))
    rotated = cv2.warpAffine(original_image, rotation_matrix, canvas_size)

    scale_shift = canvas_center - rotation_and_scale @ source_center
    scaled_matrix = np.column_stack((rotation_and_scale, scale_shift))
    scaled = cv2.warpAffine(original_image, scaled_matrix, canvas_size)

    # move the output origin to show more of the fitted image around the square
    left = (width - ARCFACE_SIZE) // 2
    top = (height - ARCFACE_SIZE) // 2
    offset = (left, top)
    preview_matrix = matrix.copy()
    preview_matrix[:, 2] += offset
    positioned = cv2.warpAffine(original_image, preview_matrix, canvas_size)
    end = (left + ARCFACE_SIZE - 1, top + ARCFACE_SIZE - 1)
    cv2.rectangle(positioned, offset, end, GOLD, 2)

    # keep the fitted detections and their target marks visible in different colors
    fitted_points = cv2.transform(source_points[None], preview_matrix)[0]
    draw_target_points(positioned, 1, offset)
    for x, y in fitted_points:
        center = (round(x), round(y))
        cv2.circle(positioned, center, 3, CYAN, 1, cv2.LINE_AA)
    return positioned, rotated, scaled


preview_box = create_image_box(befoglalo, "Camera / capture", 0, 0)
annotation_box = create_image_box(befoglalo, "Annotated image", 0, 1)
alignment_box = create_image_box(befoglalo, "Aligned image", 1, 0)
crop_box = create_image_box(befoglalo, "Face crop", 1, 1)
preview_box.configure(text="Starting camera")

prep_view = Frame(window)
for index in range(2):
    prep_view.grid_rowconfigure(index, weight=1, uniform="prep_rows")
for index in range(3):
    prep_view.grid_columnconfigure(index, weight=1, uniform="prep_columns")

prep_camera_box = create_image_box(prep_view, "1. Original snapshot", 0, 0)
prep_annotation_box = create_image_box(prep_view, "2. YOLO11Face landmarks", 0, 1)
template_box = create_image_box(prep_view, "3. ArcFace template · 112 × 112", 0, 2, GOLD)
position_box = create_image_box(prep_view, "5. Mapping", 1, 1)
model_input_box = create_image_box(prep_view, "6. Buffalo L input · 112 × 112", 1, 2, GOLD)

# both component views explain the fitted warp using the same display scale
component_box = Frame(prep_view, bd=1, relief=SOLID)
component_box.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
component_box.grid_columnconfigure(0, weight=1, uniform="components")
component_box.grid_columnconfigure(1, weight=1, uniform="components")
component_box.grid_rowconfigure(1, weight=1)
component_title = Label(component_box, text="4. Inside one warp")
component_title.grid(row=0, column=0, columnspan=2, sticky="ew", pady=4)
rotation_box = create_image_box(component_box, "Rotation", 1, 0)
scale_box = create_image_box(component_box, "Rotation and scale", 1, 1)

template_image = draw_arcface_template()
show_image(template_box, template_image)

showcase_views = {
    DETECTION_SHOWCASE: befoglalo,
    PREPROCESSING_SHOWCASE: prep_view,
}
camera_boxes = {
    DETECTION_SHOWCASE: preview_box,
    PREPROCESSING_SHOWCASE: prep_camera_box,
}
annotation_boxes = {
    DETECTION_SHOWCASE: annotation_box,
    PREPROCESSING_SHOWCASE: prep_annotation_box,
}
processing_boxes = {
    DETECTION_SHOWCASE: (annotation_box, alignment_box, crop_box),
    PREPROCESSING_SHOWCASE: (prep_annotation_box, position_box, rotation_box,
                             scale_box, model_input_box),
}


def clear_processing_boxes(mode):
    for label in processing_boxes[mode]:
        label.configure(image="", text="")
        label.source_image = None
        label.image = None

camera = open_cam()
current_frame = None
current_mode = DETECTION_SHOWCASE
# each showcase keeps its frozen capture until the user presses retake
captured_modes = set()
processing_active = False
processing_results = Queue()
model = None
embedding_session = None
# the lock lets one worker at a time use the shared detector
detector_lock = Lock()


def detect_image(image, quiet=False):
    # all modes reuse one detector without running it from two threads at once
    global model
    from main import DETECTOR_PATH, YOLO

    with detector_lock:
        # load the detector on its first use and keep it for later captures
        if model is None:
            model = YOLO(str(DETECTOR_PATH))
        if quiet:
            results = model(image, verbose=False)
        else:
            results = model(image)
        return results[0]


def get_embedder():
    # the preprocessing showcase and scan share the buffalo l session
    global embedding_session
    from main import RECOGNIZER_PATH
    from preprocessing import load_embedder

    # reuse the recognizer session instead of loading its weights for every face
    if embedding_session is None:
        embedding_session = load_embedder(RECOGNIZER_PATH)
    return embedding_session


def process_preprocessing_showcase(result):
    from preprocessing import create_embedding, prepare_embedding_with_transform

    # use the same five-point fit as scan and keep its matrix for the illustrations
    cpu_keypoints = result.keypoints.data.cpu()
    landmark_groups = cpu_keypoints.tolist()
    points = landmark_groups[0]
    original_image = result.orig_img
    model_input, matrix = prepare_embedding_with_transform(original_image, points)
    positioned, rotated, scaled = draw_alignment_steps(original_image, points, matrix)
    processing_results.put(("image", prep_camera_box, original_image))
    processing_results.put(("image", position_box, positioned))
    processing_results.put(("image", rotation_box, rotated))
    processing_results.put(("image", scale_box, scaled))
    processing_results.put(("image", model_input_box, model_input))

    # display and embed the same clean image, then show three values from the vector
    session = get_embedder()
    embedding = create_embedding(model_input, session)
    first = embedding[0]
    second = embedding[1]
    third = embedding[2]
    message = f"Embedding created · {embedding.size} values: {first:.4f}, {second:.4f}, {third:.4f}"
    processing_results.put(("status", embedding_label, message))


def process_capture(image_path, snapshot, mode):
    # only this worker uses the models. all widget updates stay in tkinter.
    try:
        # keep detection on the saved jpeg, but save it off the ui thread
        try:
            saved = cv2.imwrite(str(image_path), snapshot)
        except (cv2.error, OSError):
            saved = False
        if not saved:
            message = "Could not save the picture"
            print(message)
            if mode == PREPROCESSING_SHOWCASE:
                processing_results.put(("status", embedding_label, message))
            return

        from main import draw_BB, draw_landmarks, eredmeny_print, process_aligned_faces

        output_dir = input_dir.parent / "feldolgozott"
        output_dir.mkdir(parents=True, exist_ok=True)

        result = detect_image(str(image_path))
        annotated = result.orig_img.copy()
        for i, box in enumerate(result.boxes):
            eredmeny_print(box, i)
            draw_BB(box, annotated)
        if result.keypoints is not None:
            draw_landmarks(result.keypoints, annotated)
        annotated_path = output_dir / f"{image_path.stem}_processed{image_path.suffix}"
        cv2.imwrite(str(annotated_path), annotated)
        processing_results.put(("image", annotation_boxes[mode], annotated))

        face_count = len(result.boxes)
        if face_count != 1 or result.keypoints is None:
            if mode == PREPROCESSING_SHOWCASE:
                message = "Embedding unavailable · capture one face"
                processing_results.put(("status", embedding_label, message))
            return

        if mode == PREPROCESSING_SHOWCASE:
            process_preprocessing_showcase(result)
            return

        # detection showcase uses the existing eye-level rotation and box crop
        aligned_dir = input_dir.parent / "aligned"
        cropped_dir = input_dir.parent / "cropped"
        aligned_dir.mkdir(parents=True, exist_ok=True)
        cropped_dir.mkdir(parents=True, exist_ok=True)
        images = process_aligned_faces(result, None, aligned_dir, cropped_dir)
        if images:
            aligned, cropped, _ = images[0]
            processing_results.put(("image", alignment_box, aligned))
            if cropped is not None:
                processing_results.put(("image", crop_box, cropped))
    except Exception as error:
        # keep completed panels and report the failed processing step in the terminal.
        print(f"Capture processing failed: {error}")
        if mode == PREPROCESSING_SHOWCASE:
            processing_results.put(("status", embedding_label, "Embedding unavailable"))
    finally:
        # always signal completion so the retake button can become available
        processing_results.put(("done", None, None))


def poll_processing_results():
    global processing_active
    while True:
        try:
            # take the next worker update without making the window wait for a message
            kind, label, value = processing_results.get_nowait()
        except Empty:
            break
        if kind == "image":
            show_image(label, value)
        elif kind == "status":
            label.configure(text=value)
        elif kind == "done":
            processing_active = False
            refresh_capture_buttons()
    scan_view.poll_results()
    can_switch = not processing_active and not scan_view.busy
    if can_switch:
        state_value = NORMAL
    else:
        state_value = DISABLED
    for button in mode_buttons.values():
        button.configure(state=state_value)
    window.after(50, poll_processing_results)


def update_preview():
    #keeps the live image updated
    global current_frame #so that the variable is accessible outside of the function

    if current_mode == SCAN:
        current_frame = read_frame(camera)
        scan_view.show_frame(current_frame)
    elif current_mode not in captured_modes:
        current_frame = read_frame(camera) #fnc from cam_input.py
        show_image(camera_boxes[current_mode], current_frame)

    # keep exactly one callback chain, including while the preview is frozen.
    window.after(30, update_preview) #calls fnc after 30ms


def refresh_capture_buttons():
    # capture and retake reflect whether the current showcase is frozen
    if processing_active:
        button1.configure(state=DISABLED)
        retake_button.configure(state=DISABLED)
    elif current_mode in captured_modes:
        button1.configure(state=DISABLED)
        retake_button.configure(state=NORMAL)
    else:
        button1.configure(state=NORMAL)
        retake_button.configure(state=DISABLED)


def foto():
    #saves the latest image when button pressed
    global processing_active
    if current_frame is None or current_mode in captured_modes or processing_active:
        return

    # copy the current frame so later camera reads cannot change this capture
    snapshot = current_frame.copy()
    capture_time = dt.now()
    filename = capture_time.strftime("capture_%Y%m%d_%H%M%S_%f.jpg")
    image_path = input_dir / filename

    captured_modes.add(current_mode)
    show_image(camera_boxes[current_mode], snapshot)
    clear_processing_boxes(current_mode)
    if current_mode == PREPROCESSING_SHOWCASE:
        embedding_label.configure(text="Processing capture...")
    processing_active = True
    refresh_capture_buttons()
    worker = Thread(target=process_capture, args=(image_path, snapshot, current_mode),
                    daemon=True)
    worker.start()


def retake():
    if processing_active:
        return
    clear_processing_boxes(current_mode)
    if current_mode == PREPROCESSING_SHOWCASE:
        embedding_label.configure(text="No embedding yet")
    captured_modes.discard(current_mode)
    refresh_capture_buttons()


def switch_mode(mode):
    global current_mode
    if mode == current_mode or processing_active or scan_view.busy:
        return

    # hide the outgoing view before giving the camera to the next one
    previous_mode = current_mode
    if previous_mode == SCAN:
        scan_view.set_visible(False)
    else:
        showcase_views[previous_mode].pack_forget()

    current_mode = mode
    mode_heading.configure(text=mode)
    mode_buttons[previous_mode].configure(relief=RAISED)
    mode_buttons[mode].configure(relief=SUNKEN)

    if mode == SCAN:
        showcase_controls.pack_forget()
        scan_view.set_visible(True)
    else:
        showcase_controls.pack(side=BOTTOM, fill=X)
        if mode == PREPROCESSING_SHOWCASE:
            embedding_label.pack(pady=(0, 8))
        else:
            embedding_label.pack_forget()
        showcase_views[mode].pack(fill=BOTH, expand=True)
        refresh_capture_buttons()


showcase_controls = Frame(window)
button_row = Frame(showcase_controls)
button_row.pack(pady=(2, 8))
button1 = Button(button_row, text="Capture", background="purple", fg="white",
                 command=foto)
button1.pack(side=LEFT, padx=4)
retake_button = Button(button_row, text="Retake", command=retake, state=DISABLED)
retake_button.pack(side=LEFT, padx=4)

# both showcases share the controls; the embedding status belongs to preprocessing
embedding_label = Label(showcase_controls, text="No embedding yet")
showcase_controls.pack(side=BOTTOM, fill=X)
befoglalo.pack(fill=BOTH, expand=True)

scan_view = ScanView(window, detect_image, get_embedder, show_image)
detection_button = Button(mode_controls, text=DETECTION_SHOWCASE, relief=SUNKEN,
                          background="#ffffff", activebackground="#ffffff",
                          command=lambda: switch_mode(DETECTION_SHOWCASE))
preprocessing_button = Button(mode_controls, text=PREPROCESSING_SHOWCASE,
                              background="#dddddd", activebackground="#dddddd",
                              command=lambda: switch_mode(PREPROCESSING_SHOWCASE))
scan_button = Button(mode_controls, text=SCAN, foreground="white",
                     background="#245ba6", activebackground="#1d4f93",
                     activeforeground="white", command=lambda: switch_mode(SCAN))
mode_buttons = {
    DETECTION_SHOWCASE: detection_button,
    PREPROCESSING_SHOWCASE: preprocessing_button,
    SCAN: scan_button,
}
for mode_button in mode_buttons.values():
    mode_button.pack(side=LEFT, padx=2)

try:
    update_preview()
    poll_processing_results()
    window.mainloop()
finally:
    close_cam(camera)
