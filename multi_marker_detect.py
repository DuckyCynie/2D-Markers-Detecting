import cv2
import numpy as np

cap = cv2.VideoCapture(0)

THRESH_VALUE = 235  # constant
MAX_DISTANCE = 50
MAX_MISS = 5
MIN_DISTANCE = 1e9

tracks = []
next_id = 0
max_distance = MAX_DISTANCE
max_miss = MAX_MISS # maximum missing frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    # grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    #smoothen
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    # threshold 
    _, thresh = cv2.threshold(blurred, THRESH_VALUE, 255, cv2.THRESH_BINARY)

    # find contour
    contours, _ = cv2.findContours(
        thresh, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE)

    # arrays
    markers = []

    for c in contours:
        
        # noise reduction (skip all the contours having an area under 50)
        if cv2.contourArea(c) < 50:
            continue

        area = cv2.contourArea(c)
        _, radius = cv2.minEnclosingCircle(c)

        circularity = area / (3.14 * radius * radius)
        if (circularity < 0.6):
            continue

        # center measurement
        M = cv2.moments(c)
        
        if M["m00"] == 0:
            continue

        # center coordinate
        center_x = int(M["m10"]/M["m00"])
        center_y = int(M["m01"]/M["m00"])

        # save marker
        markers.append((center_x, center_y))
    
    used = set() # used markers list

    for track in tracks:
        track_x, track_y = track["pos"]

        min_distance = MIN_DISTANCE
        best_index = -1
        
        for i, (center_x, center_y) in enumerate(markers):
            if i in used:
                continue
            
            # calculate distance
            distance = (center_x - track_x)**2 + (center_y - track_y)**2

            # find nearest marker
            if distance < min_distance:
                min_distance = distance
                best_index = i

        # matching 
        if min_distance < max_distance**2:
            center_x, center_y = markers[best_index]
            track["pos"] = (center_x, center_y)
            track["miss"] = 0
            used.add(best_index)
        else:
            track["miss"] += 1

    for i, (center_x, center_y) in enumerate(markers):
        if i not in used:
            tracks.append({"id": next_id, 
                           "pos": (center_x, center_y), 
                           "miss": 0})
            next_id += 1
    
    new_tracks = []

    for t in tracks:
        if t["miss"] < max_miss:
            new_tracks.append(t)
    
    tracks = new_tracks

    for t in tracks:
        center_x, center_y = t["pos"]
        track_id = t["id"]

        cv2.circle(frame, (center_x, center_y), int(radius), (0, 0, 255), 2)
        cv2.circle(frame, (center_x, center_y), 2, (0, 255, 0), -1)

        cv2.putText(frame, f"ID {track_id}", (center_x + 10, center_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


    cv2.imshow("Frame", frame)
    cv2.imshow("Binary-converted", thresh)
    cv2.imshow("Grayscale", gray)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()