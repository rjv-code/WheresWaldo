"""
Candidate verification and stopping logic for the Waldo search (issue #8).

Pieces:
  detections_in_region()  - which YOLO detections fall inside a grid region
  verify_candidate()      - is a detection a plausible Waldo box? (confidence, size, shape)
  select_candidate()      - the best verified detection in a region, or None
  StoppingRule            - when the search should stop
  SearchTracker           - follows a search region by region and gives the final answer

Stopping modes:
  "early"      - stop at the first region whose best candidate has confidence >= stop_conf.
                 Fast, but the remaining regions are never searched.
  "hybrid"     - stop early only when confidence >= stop_conf (very sure). Otherwise keep
                 searching; when every region is checked (or the step budget runs out),
                 declare the best candidate with confidence >= min_conf.
  "exhaustive" - always search every region, then declare the best candidate >= min_conf.

In "hybrid" and "exhaustive", if no region has a candidate >= min_conf after all regions are
searched, the result is "none": the search reports that Waldo was not found.
"""
from dataclasses import dataclass, field

MODES = ("early", "hybrid", "exhaustive")


@dataclass
class Candidate:
    box: tuple          # (x1, y1, x2, y2) in page pixels
    conf: float         # YOLO confidence
    cell: int = -1      # grid region it came from, if known


def box_center(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def detections_in_region(dets, rect):
    """Detections [x1, y1, x2, y2, conf] whose center lies inside rect (x1, y1, x2, y2)."""
    out = []
    for d in dets:
        cx, cy = box_center(d)
        if rect[0] <= cx < rect[2] and rect[1] <= cy < rect[3]:
            out.append(Candidate(box=tuple(float(v) for v in d[:4]), conf=float(d[4])))
    return out


def verify_candidate(cand, min_conf=0.0, min_side=0.0, aspect_range=None):
    """True if the candidate is a plausible Waldo box.

    min_conf     : lowest confidence accepted
    min_side     : shortest allowed box side in pixels (filters tiny specks)
    aspect_range : (low, high) allowed height / width; Waldo boxes are usually taller than wide.
                   None skips the shape check.
    """
    x1, y1, x2, y2 = cand.box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0 or cand.conf < min_conf:
        return False
    if min(w, h) < min_side:
        return False
    if aspect_range is not None:
        ratio = h / w
        if not (aspect_range[0] <= ratio <= aspect_range[1]):
            return False
    return True


def select_candidate(dets, rect=None, min_conf=0.0, min_side=0.0, aspect_range=None, cell=-1):
    """Most confident verified detection (inside rect, if given), or None."""
    cands = detections_in_region(dets, rect) if rect is not None else [
        Candidate(box=tuple(float(v) for v in d[:4]), conf=float(d[4])) for d in dets]
    good = [c for c in cands if verify_candidate(c, min_conf, min_side, aspect_range)]
    if not good:
        return None
    best = max(good, key=lambda c: c.conf)
    best.cell = cell
    return best


@dataclass
class StoppingRule:
    mode: str = "early"
    stop_conf: float = 0.7    # "certain enough to stop now"
    min_conf: float = 0.25    # lowest confidence that can still be declared at the end

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "early":
            self.min_conf = self.stop_conf   # early mode only ever declares confident finds
        if self.min_conf > self.stop_conf:
            raise ValueError("min_conf must not be higher than stop_conf")


@dataclass
class SearchResult:
    status: str          # "stopped_early", "best_after_search", or "none"
    cell: int            # region of the declared candidate, -1 if none
    conf: float          # its confidence, 0.0 if none
    regions_checked: int
    all_searched: bool


@dataclass
class SearchTracker:
    """Feed it one region at a time with observe(); call result() when the search ends."""
    rule: StoppingRule
    n_regions: int
    checked: set = field(default_factory=set)
    best_cell: int = -1
    best_conf: float = 0.0
    stopped_early: bool = False

    def observe(self, cell, conf):
        """Record the best verified confidence in a region (0 if none). Returns True to stop now."""
        if self.stopped_early:
            return True
        self.checked.add(cell)
        if conf >= self.rule.min_conf and conf > self.best_conf:
            self.best_cell, self.best_conf = cell, float(conf)
        if self.rule.mode in ("early", "hybrid") and conf >= self.rule.stop_conf:
            self.best_cell, self.best_conf = cell, float(conf)
            self.stopped_early = True
            return True
        return False

    @property
    def all_searched(self):
        return len(self.checked) >= self.n_regions

    def result(self):
        """Final answer: the early stop, the best candidate after searching, or none."""
        if self.stopped_early:
            status = "stopped_early"
        elif self.best_cell >= 0:
            status = "best_after_search"
        else:
            status = "none"
        return SearchResult(status=status, cell=self.best_cell if status != "none" else -1,
                            conf=self.best_conf if status != "none" else 0.0,
                            regions_checked=len(self.checked), all_searched=self.all_searched)
