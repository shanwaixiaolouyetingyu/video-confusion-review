from backend.cv_engine.webcam_tracker import PersonalBaselineCalibrator


def test_missing_face_cannot_lock_default_baseline_and_recovers():
    c = PersonalBaselineCalibrator()
    for i in range(161):
        pending, progress, remaining = c.update(i / 10, 0, 0, 0, False)
    assert pending and progress < 1 and remaining > 0
    for i in range(161, 321):
        pending, progress, _ = c.update(i / 10, .34, .28, 70, True)
    assert not pending and progress == 1
    assert max(c.calibrate_scores(.34, .28)) < .05
    assert c.calibrate_scores(.70, .28)[0] > .7


def test_idle_gap_cannot_replace_valid_samples():
    c = PersonalBaselineCalibrator()
    for t in (0, 1, 1.1, 1.2, 1.3, 1.4, 60):
        pending, progress, _ = c.update(t, .34, .28, 70, True)
    assert pending and progress < 1


def test_normal_calibration_and_reset():
    c = PersonalBaselineCalibrator()
    for i in range(152):
        pending, progress, _ = c.update(i / 10, .21, .18, 70, True)
    assert not pending and progress == 1
    c.reset()
    assert c.update(25, 0, 0, 0, False)[:2] == (True, 0)
