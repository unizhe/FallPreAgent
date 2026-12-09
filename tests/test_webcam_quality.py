import cv2
import numpy as np

from fallpre.weekly.webcam_quality import LiveCameraQuality


def texture():
    return np.random.default_rng(17).integers(35, 225, (360, 480, 3), dtype=np.uint8)


def test_reference_requires_a_second_observation_and_detects_movement():
    quality = LiveCameraQuality()
    frame = texture()
    assert quality.update(frame, [])['camera_stable'] is None
    assert quality.update(frame, [])['camera_stable'] is True
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 12], [0, 1, 0]]), (480, 360))
    assert quality.update(moved, [])['camera_stable'] is False
    assert quality.update(moved, [])['camera_stable'] is False
    assert quality.update(moved, [])['code'] == 'camera_moved'
    # Moving back does not silently restore the geometry baseline.
    assert quality.update(frame, [])['code'] == 'camera_moved'
    replacement = LiveCameraQuality()
    replacement.update(moved, [])
    assert replacement.update(moved, [])['camera_stable'] is True


def test_one_bad_fit_abstains_and_requires_original_reference_twice():
    q = LiveCameraQuality()
    original = texture()
    q.update(original, [], 0.)
    q.update(original, [], .1)
    moved = cv2.warpAffine(original, np.float32([[1, 0, 6], [0, 1, 0]]), (480, 360))
    result = q.update(moved, [], .2)
    assert result['camera_stable'] is False
    assert result['code'] == 'camera_motion_pending'
    assert q.update(original, [], .3)['camera_stable'] is None
    assert q.update(original, [], .4)['camera_stable'] is True
    assert q.generation == 1 and q.reference_t == 0.
    assert np.array_equal(q.reference, cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))


def test_unknown_frames_and_gaps_do_not_confirm_camera_motion():
    q = LiveCameraQuality()
    original = texture()
    q.update(original, [], 0.)
    q.update(original, [], .1)
    moved = cv2.warpAffine(original, np.float32([[1, 0, 6], [0, 1, 0]]), (480, 360))
    assert q.update(moved, [], .2)['camera_stable'] is False
    assert q.update(np.zeros_like(original), [], .3)['camera_stable'] is None
    assert q.update(moved, [], .4)['code'] == 'camera_motion_pending'
    assert q.update(moved, [], 1.)['code'] == 'camera_motion_pending'
    assert not q.moved


def test_missing_background_or_lighting_is_unknown_not_stable():
    quality = LiveCameraQuality()
    assert quality.update(np.zeros((360, 480, 3), np.uint8), [])['camera_stable'] is None
    blank = np.full((360, 480, 3), 128, np.uint8)
    assert quality.update(blank, [])['code'] == 'background_features_missing'
    hidden = [{'box': [0, 0, 480, 360]}]
    assert quality.update(texture(), hidden)['code'] == 'background_hidden'


def test_person_pixels_do_not_define_camera_motion():
    quality = LiveCameraQuality()
    frame = texture()
    people = [{'box': [150, 60, 330, 300]}]
    quality.update(frame, people)
    changed = frame.copy()
    changed[60:300, 150:330] = 0
    assert quality.update(changed, people)['camera_stable'] is True


def test_quality_metrics_include_pixels_remaining_after_person_mask():
    quality = LiveCameraQuality()
    frame = texture()
    people = [{'box': [150, 60, 330, 300]}]
    warmup = quality.update(frame, people, 0.)
    metrics = warmup['metrics']
    assert metrics['background_pixels'] < frame.shape[0] * frame.shape[1]
    assert metrics['background_pixels'] > 0
    assert 0 <= metrics['dark_fraction'] <= 1
    assert 0 <= metrics['bright_fraction'] <= 1
    assert len(metrics['luma_histogram']) == 16
    assert metrics['dark_cutoff'] == 25
    assert metrics['bright_cutoff'] == 245
    assert metrics['lighting_reject_fraction'] == .8

    stable = quality.update(frame, people, .1)
    assert stable['camera_stable'] is True
    assert stable['metrics']['background_pixels'] == metrics['background_pixels']
    assert stable['metrics']['mean_luma'] is not None


def test_resolution_change_requires_restart():
    quality = LiveCameraQuality()
    quality.update(texture(), [])
    assert quality.update(texture()[:, :400], [])['camera_stable'] is False


def other_texture():
    return np.random.default_rng(923).integers(35,225,(360,480,3),dtype=np.uint8)


def test_unverified_bad_start_reference_recovers_only_after_fixed_candidate_verification():
    q=LiveCameraQuality()
    q.update(texture(),[],0.)
    new=other_texture()
    for t in [.1,.2,.3,.4]:
        result=q.update(new,[],t)
        assert result['camera_stable'] is None
    result=q.update(new,[],.5)
    assert result['camera_stable'] is True and result['code']=='reference_recovered'
    assert result['metrics']['reference_generation']==2
    assert result['metrics']['matches']>=12
    assert q.update(new,[],.6)['code']=='stable'


def test_brief_loss_of_trusted_reference_keeps_original():
    q=LiveCameraQuality();q.update(texture(),[],0.);q.update(texture(),[],.1)
    for i in range(2,20):
        assert q.update(other_texture(),[],i*.1)['camera_stable'] is None
    assert q.generation==1
    assert q.update(texture(),[],2.)['camera_stable'] is True


def test_new_view_must_settle_after_confirmed_camera_move():
    q = LiveCameraQuality()
    original = texture()
    q.update(original, [], 0.)
    q.update(original, [], .1)

    def shifted(dx):
        return cv2.warpAffine(original, np.float32([[1, 0, dx], [0, 1, 0]]), (480, 360))

    for i in range(1, 15):
        assert q.update(shifted(8+4*i), [], .1+i*.1)['camera_stable'] is False
    assert q.moved
    for i in range(1, 11):
        assert q.update(shifted(70), [], 1.5+i*.1)['camera_stable'] is False
    recovered = q.update(shifted(70), [], 2.6)
    assert recovered['code'] == 'reference_recovered' and recovered['camera_stable']
    assert q.generation == 2 and not q.moved
    assert q.update(shifted(70), [], 2.7)['code'] == 'stable'


def test_prolonged_loss_recovers_only_with_independent_textured_background():
    q = LiveCameraQuality()
    q.update(texture(), [], 0.)
    q.update(texture(), [], .1)
    new = other_texture()
    for i in range(2, 27):
        assert q.update(new, [{'box': [0, 0, 480, 360]}], i*.1)['camera_stable'] is None
    for i in range(27, 37):
        assert q.update(new, [], i*.1)['camera_stable'] is None
    result = q.update(new, [], 3.7)
    assert result['code'] == 'reference_recovered' and result['camera_stable']
    assert result['metrics']['reference_generation'] == 2


def test_cpu_cadence_can_confirm_motion_then_recover():
    q = LiveCameraQuality()
    original = texture()
    moved = cv2.warpAffine(original, np.float32([[1, 0, 15], [0, 1, 0]]), (480, 360))
    q.update(original, [], 0.)
    q.update(original, [], .4)
    for t in (.8, 1.2, 1.6):
        assert q.update(moved, [], t)['camera_stable'] is False
    assert q.moved
    for t in (2., 2.4, 2.8):
        assert q.update(moved, [], t)['camera_stable'] is False
    assert q.update(moved, [], 3.2)['code'] == 'reference_recovered'


def test_startup_candidate_drift_and_source_gaps_do_not_count_as_stability():
    q=LiveCameraQuality();q.update(texture(),[],0.)
    base=other_texture()
    for i in range(1,10):
        moved=cv2.warpAffine(base,np.float32([[1,0,i*3],[0,1,0]]),(480,360))
        assert q.update(moved,[],i*.1)['camera_stable'] is None
    q=LiveCameraQuality();q.update(texture(),[],0.)
    for t in [.1,.2,.3]:q.update(base,[],t)
    assert q.update(base,[],1.)['camera_stable'] is None
    assert q.pending['count']==1
