"""Identify the transferred coloured box in the fixed overhead D455 view."""
import cv2
import numpy as np


def lid_contours(image):
    hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    # The station uses saturated red, yellow and green box lids on a white table.
    masks = {"red": ((hue < 8) | (hue > 170)) & (saturation > 80), "yellow": (hue >= 18) & (hue <= 39),
             "green": (hue >= 40) & (hue <= 88)}
    for color, mask in masks.items():
        pixels = ((mask & (saturation > 65) & (value > 45)) * 255).astype("uint8")
        # Remove isolated colour speckles before closing gaps in the lid grid.
        pixels = cv2.morphologyEx(pixels, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pixels = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            # Reject tiny highlights, cables and merged, non-box-shaped silhouettes.
            if (min(w, h) < min(image.shape[:2]) / 16 or min(w, h) < .55 * max(w, h)
                    or cv2.contourArea(contour) < .55 * w * h):
                continue
            yield color, (x, y, x+w, y+h), contour


def boxes(image):
    return [(color, bbox) for color, bbox, _ in lid_contours(image)]


def lid_edge_deg(frame, item):
    """Image-plane lid edge orientation, modulo 90 degrees for a square lid."""
    for color, bbox, contour in lid_contours(frame):
        if (color, bbox) == item:
            angle = cv2.minAreaRect(contour)[2]
            return (angle + 45) % 90 - 45
    raise ValueError("推前 D455 帧中没有对应的盒盖轮廓")


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def inside(b, roi, shape):
    h, w = shape[:2]
    u, v = (b[0]+b[2])/(2*w), (b[1]+b[3])/(2*h)
    return roi[0] <= u <= roi[2] and roi[1] <= v <= roi[3]


class TransferredBox:
    def __init__(self, initial, spec, expected_color=None):
        self.before = boxes(initial)
        self.shape = initial.shape
        self.table = spec["table_roi_normalized"]
        self.fixture = spec["fixture_roi_normalized"]
        self.fixture_boxes = [(c, b) for c, b in self.before if inside(b, self.fixture, self.shape)]
        self.table_before = [item for item in self.before if inside(item[1], self.table, self.shape)]
        self.expected_color = expected_color
        self.push_reference = None

    def observe_handover(self, frame):
        # A second look before placement reveals static boxes hidden at startup.
        self.table_before.extend((c, b) for c, b in boxes(frame) if inside(b, self.table, self.shape))

    def new_on_table(self, after):
        return [(c, b) for c, b in after if inside(b, self.table, self.shape)
                and (self.expected_color is None or c == self.expected_color)
                and not any(c == old and overlaps(b, box) for old, box in self.table_before)]

    def observe_before_push(self, frame):
        if self.expected_color is None:
            return self.locate(frame)
        after = boxes(frame)
        source = [b for c, b in self.fixture_boxes if c == self.expected_color]
        if source and all(any(c == self.expected_color and overlaps(b, seen) for c, seen in after)
                          for b in source):
            return None
        candidates = self.new_on_table(after)
        self.push_reference = candidates[0] if len(candidates) == 1 else None
        return self.push_reference

    def locate(self, frame):
        after = boxes(frame)
        candidates = self.new_on_table(after)
        if self.expected_color is not None and len(candidates) != 1:
            return None
        if self.push_reference is not None:
            # Both observations now see the lid on the same table. Do not use
            # the silhouette of the partly hidden box in its seat as its size.
            references = [self.push_reference]
        else:
            references = [(c, b) for c, b in self.fixture_boxes
                          if not any(c == seen and overlaps(b, box) for seen, box in after)]
        matched = []
        for c, b in candidates:
            size = np.subtract(b[2:], b[:2])
            for source_color, src in references:
                ratio = size / np.subtract(src[2:], src[:2])
                if c == source_color and np.all((ratio > .65) & (ratio < 1.5)):
                    matched.append((c, b))
                    break
        return matched[0] if len(matched) == 1 else None


class SettledBox:
    """All four edges must stay within pixel jitter over a continuous window."""
    def __init__(self, seconds, jitter_px):
        self.seconds = seconds
        self.jitter_px = jitter_px
        self.anchor = self.since = self.last = None

    def update(self, stamp_s, item):
        if item is None or (self.last is not None and not 0 < stamp_s-self.last < .5):
            self.anchor = None
        self.last = stamp_s
        if item is None:
            return False
        color, bbox = item
        if (self.anchor is None or color != self.anchor[0] or
                max(abs(a-b) for a, b in zip(bbox, self.anchor[1])) > self.jitter_px):
            self.anchor, self.since = item, stamp_s
        return stamp_s - self.since >= self.seconds
