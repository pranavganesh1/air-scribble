from math import dist


class FingerMotion:
    """Detect strokes too small for the full-frame foreground pixel threshold."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.last_seen = self.active_until = float('-inf')

    def moving(self, tip, now):
        if now - self.last_seen > .25:
            self.reset()
        if tip is None:
            return False
        self.last_seen = now
        if self.anchor is None:
            self.anchor = tip
        elif dist(self.anchor, tip) >= .022:
            self.anchor = tip
            self.active_until = now + .12
        return now < self.active_until


class MotionClip:
    """Collect frames at the demo cadence, then settle or fill the model window."""

    def __init__(self, frame_count, interval=.18, settle=.5, minimum=4):
        self.frame_count = frame_count
        self.interval = interval
        self.settle = settle
        self.minimum = min(minimum, frame_count)
        self.reset()

    def reset(self):
        self.frames = []
        self.last_motion = self.last_frame = float('-inf')

    def update(self, motion, now, frame):
        if motion:
            self.last_motion = now
            if now - self.last_frame >= self.interval:
                self.frames.append(frame)
                self.last_frame = now
        if len(self.frames) >= self.frame_count or (self.frames and now - self.last_motion >= self.settle):
            frames = self.frames if len(self.frames) >= self.minimum else None
            self.reset()
            return frames
        return None


class MotionMask:
    def __init__(self, threshold):
        import cv2

        self.cv2 = cv2
        self.threshold = threshold
        self.background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def moving(self, frame):
        cv2 = self.cv2
        mask = cv2.threshold(self.background.apply(frame), 200, 255, cv2.THRESH_BINARY)[1]
        return cv2.countNonZero(cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)) > self.threshold
