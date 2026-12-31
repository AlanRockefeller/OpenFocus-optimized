"""Hot pixels in camera-linear RAW photos, which sit far below the fixed contrast of the other searches."""
import cv2
import numpy as np
import pytest

from utils.linear_defects import find_linear_defects, is_linear_stack
from utils.sensor_cleanup import repair_persistent_defects

HEIGHT, WIDTH = 240, 280
SPOTS = ((50, 60), (120, 140), (190, 220), (60, 230))


class _LinearPhoto(np.ndarray):
    """A photo that says it holds camera-linear pixels, as RAW source frames do."""
    linear_metadata = object()


def _scene(seed=5):
    noise = np.random.default_rng(seed).normal(size=(HEIGHT + 120, WIDTH + 120, 3)).astype(np.float32)
    coarse = cv2.GaussianBlur(noise, (0, 0), 12)
    fine = cv2.GaussianBlur(noise, (0, 0), 0.8)
    return 1800 + 600 * coarse / coarse.std() + 40 * fine / fine.std()


def _stamp(photo, spots, height):
    """A hot photosite after demosaicing: full height at its centre, about half on the pixels beside it."""
    for row, col in spots:
        photo[row, col] += height
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            photo[row + dy, col + dx] += height * 0.45


def _stack(count=9, step=7, height=2500, *, linear=True, spots=SPOTS, extra=None):
    """Photos of a scene that moves ``step`` pixels each, with hot pixels that keep their place on the sensor.

    ``extra(index, photo)`` may add more to each photo before it is quantized.
    """
    scene, photos = _scene(), []
    for index in range(count):
        top, left = 10 + step * index, 15 + step * index // 2
        photo = scene[top:top + HEIGHT, left:left + WIDTH].copy()
        _stamp(photo, spots, height)
        if extra is not None:
            extra(index, photo)
        photo = np.clip(np.rint(photo), 0, 65535).astype(np.uint16)
        photos.append(photo.view(_LinearPhoto) if linear else photo)
    return photos


def _worst(photo, spot):
    """Brightest excess over the 5x5 median within two pixels of a spot."""
    row, col = spot
    median = cv2.medianBlur(np.asarray(photo), 5).astype(np.int32)
    window = np.asarray(photo)[row - 2:row + 3, col - 2:col + 3].astype(np.int32)
    return int((window - median[row - 2:row + 3, col - 2:col + 3]).max())


def test_faint_linear_hot_pixels_are_found_with_their_spread():
    photos = _stack()
    assert is_linear_stack(photos)
    sites = set(find_linear_defects(photos).tolist())
    for row, col in SPOTS:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                assert (row + dy) * WIDTH + col + dx in sites
    assert len(sites) == 9 * len(SPOTS)


def test_repair_brings_linear_hot_pixels_down_to_the_noise():
    photos = _stack()
    before = [_worst(photos[4], spot) for spot in SPOTS]
    repaired = repair_persistent_defects(photos)
    after = [_worst(np.asarray(repaired[4]), spot) for spot in SPOTS]
    assert min(before) > 1500
    assert max(after) < 150


def test_only_camera_linear_stacks_are_searched():
    photos = _stack(linear=False)
    assert not is_linear_stack(photos)
    assert find_linear_defects(photos) is None


def test_eight_bit_photos_are_left_to_the_other_searches():
    photos = [(np.asarray(photo) >> 8).astype(np.uint8).view(_LinearPhoto) for photo in _stack()]
    assert find_linear_defects(photos) is None


def test_too_few_photos_to_tell_a_hot_pixel_from_detail():
    assert find_linear_defects(_stack(count=4)) is None


def test_a_bright_spot_that_moves_with_the_picture_is_kept():
    photos = _stack(spots=(), extra=lambda index, photo: _stamp(photo, [(100 + 7 * index, 100 + 3 * index)], 2500))
    assert find_linear_defects(photos) is None


def test_spots_in_a_minority_of_photos_are_kept():
    photos = _stack(spots=(), extra=lambda index, photo: index < 4 and _stamp(photo, SPOTS[:1], 2500))
    assert find_linear_defects(photos) is None


def test_margin_grows_with_the_brightness_around_a_pixel():
    dark = _stack(height=2000)
    bright = [np.clip(np.asarray(photo).astype(np.int32) + 20000, 0, 65535).astype(np.uint16).view(_LinearPhoto)
              for photo in dark]
    assert find_linear_defects(dark) is not None
    assert find_linear_defects(bright) is None


def test_cancellation_stops_the_search():
    from utils.sensor_cleanup import SensorCleanupCancelled
    with pytest.raises(SensorCleanupCancelled):
        find_linear_defects(_stack(), should_cancel=lambda: True)


def test_clipped_highlights_are_not_taken_for_hot_pixels():
    def clip(index, photo):
        photo[150:230, 20:120] = 70000
    assert find_linear_defects(_stack(spots=(), extra=clip)) is None
    found = set(find_linear_defects(_stack(extra=clip)).tolist())
    assert len(found) == 9 * len(SPOTS)
