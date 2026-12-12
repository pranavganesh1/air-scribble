import math


class Dwell:
    def __init__(self, seconds=.85, maximum_gap=.25):
        self.seconds = seconds
        self.maximum_gap = maximum_gap
        self.target = None
        self.started = self.last = 0.0
        self.latched = False

    def update(self, target, now, armed=True):
        if not armed:
            self.latched = False
            target = None
        if not target or target != self.target or now - self.last > self.maximum_gap:
            self.target = target
            self.started = now
        self.last = now
        if not target or self.latched:
            return 0.0, False
        duration = self.seconds * (1.5 if target in ('CLEAR', 'CONFIRM_END') else 1)
        progress = min(1.0, (now - self.started) / duration)
        self.latched = progress >= 1
        return progress, self.latched


def hand_pose(world):
    """Classify extended fingers by 3D joint angles, independent of hand rotation."""
    def extended(mcp, pip, tip):
        a = tuple(getattr(world[mcp], axis) - getattr(world[pip], axis) for axis in 'xyz')
        b = tuple(getattr(world[tip], axis) - getattr(world[pip], axis) for axis in 'xyz')
        lengths = math.hypot(*a) * math.hypot(*b)
        return lengths > 0 and sum(x * y for x, y in zip(a, b)) / lengths < -.72

    fingers = tuple(extended(i, i + 1, i + 3) for i in (5, 9, 13, 17))
    if all(fingers):
        return 'command'
    if fingers == (True, False, False, False):
        return 'write'
    return 'neutral'
