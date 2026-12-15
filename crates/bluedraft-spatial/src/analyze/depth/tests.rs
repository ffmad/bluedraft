use super::*;

fn frame(column: impl Fn(u32) -> u16) -> Depth {
    Depth::from_fn(96, 64, |x, _| Luma([column(x)]))
}

fn sample(survey: &mut Survey, depth: &Depth, sign: f64) {
    survey
        .integrate(
            depth,
            [48., 48., 47.5, 31.5],
            [
                [sign, 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., sign, 0.],
                [0., 0., 0., 1.],
            ],
        )
        .unwrap();
}
fn single(depth: &Depth) -> DepthReport {
    let mut s = Survey::default();
    sample(&mut s, depth, 1.);
    s.report().unwrap()
}

#[test]
fn a_return_or_a_single_scan_line_does_not_support_a_surface() {
    let mut sparse = frame(|_| 0);
    sparse[(47, 31)] = Luma([3000]);
    let r = single(&sparse);
    assert_eq!(r.valid_rays, 1);
    assert!(!r.supported());
    assert!(!single(&frame(|x| if x == 47 { 3000 } else { 0 })).supported());
    assert!(single(&frame(|_| 3000)).supported());
}

#[test]
fn repeated_frames_do_not_add_coverage_or_camera_baseline() {
    let region = Region {
        id: "field".into(),
        min_m: [-1., -1., 2.8],
        max_m: [1., 1., 3.1],
    };
    let mut s = Survey::new(vec![region]).unwrap();
    let near = frame(|_| 3000);
    for _ in 0..12 {
        sample(&mut s, &near, 1.)
    }
    let r = s.report().unwrap();
    assert_eq!((r.frame_count, r.unique_frames, r.viewpoints), (12, 1, 1));
    assert_eq!(r.valid_rays, 96 * 64);
    assert_eq!(r.regions[0].hits, 1024);
    assert_eq!(r.compared, 0);
    assert_eq!(r.patches[0].views, 1);
}

#[test]
fn return_after_reverse_view_still_compares_earlier_overlap() {
    let mut s = Survey::default();
    let near = frame(|_| 3000);
    sample(&mut s, &near, 1.);
    sample(&mut s, &near, -1.);
    sample(&mut s, &frame(|_| 5000), 1.);
    let r = s.report().unwrap();
    assert_eq!((r.unique_frames, r.viewpoints), (3, 1));
    assert_eq!(r.compared, 96 * 64);
    assert_eq!(r.conflicts, 96 * 64);
    assert_eq!(r.conflict_regions.len(), 1);
    let region = &r.conflict_regions[0];
    assert!(region.min_m[2] < 3. && region.max_m[2] > 3.);
    assert!(region.min_m[2] > 2.99);
}

#[test]
fn identical_revisit_checks_intervening_geometry_only_once() {
    let mut s = Survey::default();
    let far = frame(|_| 5000);
    sample(&mut s, &far, 1.);
    sample(&mut s, &frame(|_| 3000), 1.);
    sample(&mut s, &far, 1.);
    sample(&mut s, &far, 1.);
    let r = s.report().unwrap();
    assert_eq!(r.unique_frames, 2);
    assert_eq!(r.valid_rays, 2 * 96 * 64);
    assert_eq!(r.compared, 2 * 96 * 64);
    assert_eq!(r.conflicts, 96 * 64);
}

#[test]
fn a_nearer_occluder_does_not_erase_an_existing_surface() {
    let mut s = Survey::default();
    sample(&mut s, &frame(|_| 3000), 1.);
    sample(&mut s, &frame(|_| 2100), 1.);
    let r = s.report().unwrap();
    assert_eq!(r.conflicts, 0);
    assert!(r.conflict_regions.is_empty());
}

#[test]
fn free_space_and_missing_data_are_never_interchangeable() {
    for empty in [0, 5000] {
        let r = single(&frame(|x| if (32..64).contains(&x) { empty } else { 3000 }));
        assert!(r.regions.is_empty());
        assert_eq!(r.openings.len(), usize::from(empty != 0));
        assert_eq!(r.unknown.len(), usize::from(empty == 0));
        let gap = if empty == 0 {
            &r.unknown[0]
        } else {
            &r.openings[0]
        };
        assert_eq!(gap.rays == 0, empty == 0);
        assert_eq!(gap.views == 0, empty == 0);
        assert!((gap.center_m[2] - 3.).abs() < 0.001);
        assert!(gap.center_m[0].abs() < 0.02);
        assert!((gap.size_m[0] - 2.).abs() <= 0.08);
        let sides: Vec<_> = r.patches.iter().filter(|p| p.plane == gap.plane).collect();
        assert_eq!(sides.len(), 2);
        for side in sides {
            assert!(side.center_m[0].abs() > side.size_m[0] / 2. + 0.95);
        }
    }
}

#[test]
fn do_not_close_a_thin_traversed_gap() {
    let r = single(&frame(|x| if x == 31 { 5000 } else { 3000 }));
    let gap = (31. - 47.5) * 3. / 48.;
    assert_eq!(r.openings.len(), 1);
    let open = &r.openings[0];
    assert!(open.rays > 0);
    for patch in r.patches.iter().filter(|p| p.plane == open.plane) {
        assert!((patch.center_m[0] - gap).abs() > patch.size_m[0] / 2.);
    }
}

#[test]
fn vertical_oblique_patch_retains_measured_heading() {
    let r = single(&frame(|x| {
        (2500. / (1. - 0.45 * (x as f64 - 47.5) / 48.)).round() as u16
    }));
    assert!(r.supported());
    let patch = &r.patches[0];
    assert_eq!(patch.v, [0., 1., 0.]);
    assert!((patch.u[2].abs() - 0.4104).abs() < 0.003);
}

#[test]
fn prior_report_replays_without_adding_new_fields() {
    let previous = serde_json::json!({"planes":[],"regions":[],"frame_count":1,"valid_rays":400,"compared":0,"conflicts":0});
    let report: DepthReport = serde_json::from_value(previous.clone()).unwrap();
    assert_eq!(serde_json::to_value(report).unwrap(), previous);
}

#[test]
fn extracts_more_than_twenty_planes_in_multi_room_survey() {
    let mut s = Survey::default();
    // 24 distinct parallel walls spaced 2.0m apart along X, each observed by its own camera view.
    for i in 0..24 {
        let ox = i as f64 * 4.0;
        let z_mm = 2000 + (i as u16) * 250;
        let d = frame(|_| z_mm);
        s.integrate(
            &d,
            [48., 48., 47.5, 31.5],
            [
                [1., 0., 0., ox],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.],
            ],
        )
        .unwrap();
    }
    let r = s.report().unwrap();
    assert!(
        r.planes.len() >= 24,
        "expected >= 24 extracted planes after lifting cap, got {}",
        r.planes.len()
    );
}
