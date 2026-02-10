# This file is created by Minyi Liu (GitHub ID: MiniMinyi)
# The hash algorithm is copied from:
# https://github.com/hjaurum/DHash/blob/master/dHash.py


def _intersect(rect1, rect2):
    """
    Check whether two rectangles intersect.
    :param rect1, rect2: a rectangle represented with a turple(x,y,w,h,approxPoly_corner_count)
    :return whether the two rectangles intersect
    """
    # check x
    x_intersect = False
    if rect1[0] <= rect2[0] and rect2[0] - rect1[0] < rect1[2]:
        x_intersect = True
    if rect2[0] <= rect1[0] and rect1[0] - rect2[0] < rect2[2]:
        x_intersect = True
    # check y
    y_intersect = False
    if rect1[1] <= rect2[1] and rect2[1] - rect1[1] < rect1[3]:
        y_intersect = True
    if rect2[1] <= rect1[1] and rect1[1] - rect2[1] < rect2[3]:
        y_intersect = True
    return x_intersect and y_intersect


def load_image_from_path(img_path):
    """
    Load an image from path
    :param img_path: The path to the image
    :return:
    """
    import cv2
    return cv2.imread(img_path)


def load_image_from_buf(img_bytes):
    """
    Load an image from a byte array
    :param img_bytes: The byte array of an image
    :return:
    """
    import cv2
    import numpy
    img_bytes = numpy.array(img_bytes)
    return cv2.imdecode(img_bytes, cv2.IMREAD_UNCHANGED)


## query yolo & merge result
def find_views_merge(img, img_path=None, api_url="http://127.0.0.1:8000/detect/", merge_strategy="union"):
    """
    Merge YOLO detection results with traditional CV find_views results.
    
    :param img: numpy.ndarray, representing an image in opencv
    :param img_path: str, path to the image file (for YOLO API call)
    :param api_url: str, YOLO API endpoint URL
    :param merge_strategy: str, "union" (combine all), "yolo_only", or "cv_only"
    :return: a list of rectangles, each of which is a tuple (x,y,w,h) representing an identified UI view.
    """
    import requests
    import os
    import tempfile
    import cv2
    
    cv_rectangles = find_views(img)
    print(f"CV method found {len(cv_rectangles)} rectangles")
    
    yolo_rectangles = []
    try:
        temp_file_path = None
        if img_path is None or not os.path.exists(img_path):
            temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
            temp_file_path = temp_file.name
            temp_file.close()
            cv2.imwrite(temp_file_path, img)
            img_path = temp_file_path
        with open(img_path, "rb") as image_file:
            files = {"file": (os.path.basename(img_path), image_file, "image/jpeg")}
            response = requests.post(api_url, files=files, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                detections = data.get('detections', [])
                print(f"YOLO found {len(detections)} detections")
                
                # 转换YOLO结果为(x,y,w,h)格式
                for det in detections:
                    box = det['box']
                    x1, y1, x2, y2 = [int(coord) for coord in box]
                    w = x2 - x1
                    h = y2 - y1
                    yolo_rectangles.append((x1, y1, w, h))
            else:
                print(f"YOLO API error: {response.status_code}")
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
            
    except Exception as e:
        print(f"YOLO detection failed: {e}")
    
    if merge_strategy == "yolo_only":
        return yolo_rectangles
    elif merge_strategy == "cv_only":
        return cv_rectangles
    elif merge_strategy == "union":
        return _merge_rectangles(cv_rectangles, yolo_rectangles)
    else:
        return _merge_rectangles(cv_rectangles, yolo_rectangles)

def _merge_rectangles(cv_rects, yolo_rects):
    """
    Merge CV and YOLO rectangles by combining ANY overlapping ones into larger rectangles.
    
    :param cv_rects: list of (x,y,w,h) tuples from CV method
    :param yolo_rects: list of (x,y,w,h) tuples from YOLO
    :return: merged list of rectangles (true union)
    """
    all_rects = cv_rects + yolo_rects
    if not all_rects:
        return []
    merged_groups = []
    for rect1 in all_rects:
        merged_into_group = False
        for group in merged_groups:
            for rect2 in group:
                if _rectangles_intersect(rect1, rect2):
                    group.append(rect1)
                    merged_into_group = True
                    break
            if merged_into_group:
                break
        if not merged_into_group:
            merged_groups.append([rect1])
    final_rects = []
    for group in merged_groups:
        if len(group) == 1:
            final_rects.append(group[0])
        else:
            bounding_rect = _calculate_bounding_rectangle(group)
            final_rects.append(bounding_rect)
    return final_rects

def _rectangles_intersect(rect1, rect2):
    """
    Check if two rectangles intersect (have any overlap).
    
    :param rect1: tuple (x,y,w,h)
    :param rect2: tuple (x,y,w,h)
    :return: bool, True if rectangles intersect
    """
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    rect1_x1, rect1_y1, rect1_x2, rect1_y2 = x1, y1, x1 + w1, y1 + h1
    rect2_x1, rect2_y1, rect2_x2, rect2_y2 = x2, y2, x2 + w2, y2 + h2
    return not (rect1_x2 <= rect2_x1 or rect2_x2 <= rect1_x1 or 
                rect1_y2 <= rect2_y1 or rect2_y2 <= rect1_y1)

def _calculate_bounding_rectangle(rectangles):
    """
    Calculate the bounding rectangle that contains all given rectangles.
    
    :param rectangles: list of (x,y,w,h) tuples
    :return: tuple (x,y,w,h) representing the bounding rectangle
    """
    if not rectangles:
        return (0, 0, 0, 0)
    
    # 找到所有矩形的边界
    min_x = float('inf')
    min_y = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')
    
    for x, y, w, h in rectangles:
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x + w)
        max_y = max(max_y, y + h)
    
    # 计算包围矩形
    bounding_x = min_x
    bounding_y = min_y
    bounding_w = max_x - min_x
    bounding_h = max_y - min_y
    
    return (bounding_x, bounding_y, bounding_w, bounding_h)

def find_views(img):
    """
    Find rectangular views given a UI screenshot
    :param img: numpy.ndarray, representing an image in opencv
    :return: a list of rectangles, each of which is a tuple (x,y,w,h) representing an identified UI view.
    """
    import cv2
    x_scale = 0.3
    y_scale = 0.3
    # resize to a smaller image
    img = cv2.resize(img, (0, 0), fx=x_scale, fy=y_scale)
    # get width and height
    width = len(img)
    height = len(img[0])
    area = width * height
    # Split out each channel
    blue, green, red = cv2.split(img)

    # Run canny edge detection on each channel
    blue_edges = cv2.Canny(blue, 200, 250)
    green_edges = cv2.Canny(green, 200, 250)
    red_edges = cv2.Canny(red, 200, 250)
    # Join edges back into image
    edges = blue_edges | green_edges | red_edges
    # find contour
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    rectangle_list = []
    for index, cnt in enumerate(contours):
        contour_area = cv2.contourArea(cnt)
        # area constraint
        if contour_area < area / 300 or contour_area > area / 4:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # find approxPolyDP
        epsilon = 0.01 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        if len(approx) == 2:
            continue
        new_rectangle = (x, y, w, h, len(approx))
        should_append = True
        remove_list = []
        for index, rectangle in enumerate(rectangle_list):
            if _intersect(new_rectangle, rectangle):
                if new_rectangle[4] > rectangle[4]:
                    should_append = False
                    break
                else:
                    remove_list.append(index)
        remove_list.reverse()
        for index in remove_list:
            del rectangle_list[index]
        if should_append:
            rectangle_list.append(new_rectangle)

    result_rectangles = [
        (int(float(x)/x_scale), int(float(y)/y_scale), int(float(w)/x_scale), int(float(h)/y_scale))
        for x, y, w, h, len_approx in rectangle_list]

    # For debugging, show the image
    # print result_rectangles
    # for x, y, w, h, len_approx in rectangle_list:
    #     cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 5)
    # cv2.imshow('image', img)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    return result_rectangles


def calculate_dhash(img):
    """
    Calculate the dhash value of an image.
    :param img: numpy.ndarray, representing an image in opencv
    :return:
    """
    difference = _calculate_pixel_difference(img)
    # convert to hex
    decimal_value = 0
    hash_string = ""
    for index, value in enumerate(difference):
        if value:
            decimal_value += value * (2 ** (index % 8))
        if index % 8 == 7:  # every eight binary bit to one hex number
            hash_string += str(hex(decimal_value)[2:-1].rjust(2, "0"))  # 0xf=>0x0f
            decimal_value = 0
    return hash_string


def _calculate_pixel_difference(img):
    """
    Calculate difference between pixels
    :param img: numpy.ndarray, representing an image in opencv
    """
    import cv2
    resize_width = 18
    resize_height = 16
    # 1. resize to 18*16
    smaller_image = cv2.resize(img, (resize_width, resize_height))

    # 2. calculate grayscale
    grayscale_image = cv2.cvtColor(smaller_image, cv2.COLOR_BGR2GRAY)

    # 3. calculate difference between pixels
    difference = []
    for row in range(resize_height):
        for col in range(resize_width - 1):
            difference.append(grayscale_image[row][col] > grayscale_image[row][col + 1])
    return difference


def img_hamming_distance(img1, img2):
    """
    Calculate the hamming distance between two images
    :param img1: numpy.ndarray, representing an image in opencv
    :param img2: numpy.ndarray, representing an image in opencv
    :return: int, the hamming distance between two images
    """
    # A. use dHash value to calculate hamming distance
    if isinstance(img1, str) and isinstance(img2, str):
        return dhash_hamming_distance(img1, img2)

    # B. use numpy.ndarray to calculate hamming distance
    _hamming_distance = 0
    image1_difference = _calculate_pixel_difference(img1)
    image2_difference = _calculate_pixel_difference(img2)
    for index, img1_pix in enumerate(image1_difference):
        img2_pix = image2_difference[index]
        if img1_pix != img2_pix:
            _hamming_distance += 1
    return _hamming_distance


def dhash_hamming_distance(dhash1, dhash2):
    """
    Calculate the hamming distance between two dhash values
    :param dhash1: str, the dhash of an image returned by `calculate_dhash`
    :param dhash2: str, the dhash of an image returned by `calculate_dhash`
    :return: int, the hamming distance between two dhash values
    """
    difference = (int(dhash1, 16)) ^ (int(dhash2, 16))
    return bin(difference).count("1")
