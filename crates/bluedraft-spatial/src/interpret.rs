//! Observations are read-only. A choice changes reconstruction intent, never
//! the underlying camera record or the provenance of an unobserved surface.
pub use crate::marks::{Mark, MarkKind};
use crate::{validate_id, Observations, Source, VERSION};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Proceed,
    RequestMeasurement,
    Ask,
    RequestView,
    PreserveUnknown,
    ReviewConflict,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Choice {
    SetWidth,
    RelativeOnly,
    PreserveDamage,
    Intentional,
    AsSeen,
    Proxy,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Decision {
    pub choice: Choice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_mm: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decisions {
    pub schema: u32,
    pub evidence_id: String,
    pub answers: BTreeMap<String, Decision>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub marks: Vec<Mark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic: Option<crate::propose::Receipt>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Claim {
    pub id: String,
    pub target: String,
    pub evidence: String,
    pub message: String,
    pub action: Action,
    pub choices: Vec<Choice>,
    pub decision: Option<Decision>,
    pub blocking: bool,
}
/// Inclusive sample indices. Times are present when the capture supplies them.
/// Consecutive weak intervals are useful for targeted recapture, even when
/// enough other frames are usable. They do not prove a missing surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewRange {
    pub first: usize,
    pub last: usize,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub reason: String,
}

fn review_ranges(obs: &Observations) -> Vec<ReviewRange> {
    let mut ranges = Vec::new();
    let reason = |f: &crate::analyze::Frame| {
        if f.low_detail {
            "low_detail"
        } else if f.duplicate {
            "repeated_view"
        } else {
            ""
        }
    };
    let mut i = 0;
    while i < obs.frames.len() {
        let first = i;
        let why = reason(&obs.frames[i]);
        i += 1;
        while i < obs.frames.len() && reason(&obs.frames[i]) == why {
            i += 1;
        }
        if !why.is_empty() && i - first >= 2 {
            ranges.push(ReviewRange {
                first,
                last: i - 1,
                start_ms: obs.frames[first].time_ms,
                end_ms: obs.frames[i - 1].time_ms,
                reason: why.into(),
            });
        }
    }
    ranges
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interpretation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_size: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub survey: Option<SurveySummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub marks: Vec<Mark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub automatic: Option<crate::propose::Receipt>,
    pub schema: u32,
    pub evidence_id: String,
    pub revision: String,
    pub subject: String,
    pub source: Source,
    pub frames: usize,
    pub keyframes: Vec<usize>,
    pub keyframe_ms: Vec<u64>,
    pub duplicates: usize,
    pub low_detail: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub review_ranges: Vec<ReviewRange>,
    pub scale: Scale,
    pub width_mm: Option<f64>,
    pub observed_joints: Vec<String>,
    pub claims: Vec<Claim>,
    pub ready: bool,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    Uncalibrated,
    Relative,
    UserWidth,
    MetricDepth,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurveySummary {
    pub patches: usize,
    pub openings: usize,
    pub unknown: usize,
    pub viewpoints: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub objects: usize,
}
pub fn interpret(
    obs: &Observations,
    answers: &Decisions,
    revision: String,
) -> Result<Interpretation> {
    use Action::*;
    use Choice::*;
    ensure!(
        obs.schema == VERSION && answers.schema == VERSION,
        "unsupported spatial format"
    );
    validate_id(&obs.subject)?;
    ensure!(
        !obs.frames.is_empty() && obs.keyframes.iter().all(|&i| i < obs.frames.len()),
        "invalid observations"
    );
    let legacy = obs.analysis_version.is_none();
    ensure!(
        legacy || obs.analysis_version == Some(2),
        "unsupported spatial analysis version"
    );
    let image_size = (obs.source == Source::Image && (!legacy || !answers.marks.is_empty()))
        .then_some(obs.frames[0].size);
    if !answers.marks.is_empty() {
        crate::marks::validate(
            &answers.marks,
            image_size.ok_or_else(|| anyhow::anyhow!("marks require a single still image"))?,
        )?;
    }
    let has_depth = obs.depth.as_ref().is_some_and(|d| d.valid_rays > 0);
    let survey = obs
        .depth
        .as_ref()
        .filter(|_| !legacy)
        .map(|d| SurveySummary {
            patches: d.patches.len(),
            openings: d.openings.len(),
            unknown: d.unknown.len(),
            viewpoints: d.viewpoints,
            objects: d.objects.len(),
        });
    let mut claims = Vec::new();
    let mut add = |id: &str,
                   target: &str,
                   evidence: &str,
                   message: &str,
                   action: Action,
                   choices: Vec<Choice>,
                   blocking: bool| {
        claims.push(Claim {
            id: id.into(),
            target: target.into(),
            evidence: evidence.into(),
            message: message.into(),
            action,
            choices,
            decision: None,
            blocking,
        });
    };
    let s = &obs.subject;
    let mut width_mm = obs.width_mm;
    let mut scale = if has_depth {
        Scale::MetricDepth
    } else {
        Scale::Uncalibrated
    };
    if !has_depth && width_mm.is_none() {
        add(
            "scale",
            s,
            "width_mm",
            "No physical scale. Supply the subject width or keep a relative model.",
            RequestMeasurement,
            vec![SetWidth, RelativeOnly],
            true,
        );
    }
    if obs.keyframes.is_empty() {
        add(
            "quality",
            s,
            "frames",
            "No sharp distinct sample. Capture a clearer view or keep a proxy.",
            RequestView,
            vec![Proxy],
            true,
        );
    }
    if obs.source == Source::Image {
        let f = &obs.frames[0];
        if !f.mask_reliable || f.asymmetric == Some(true) || f.has_break() {
            let msg = if f.has_break() {
                "The outline contains an interruption. Confirm whether to preserve a break or an intentional opening before fitting."
            } else if f.mask_reliable {
                "The outline is asymmetric. Is that intentional or should visible damage be preserved?"
            } else {
                "The subject cannot be isolated reliably. Its condition is ambiguous. Confirm intent before fitting a regular shape."
            };
            add(
                "condition",
                s,
                "frames/0",
                msg,
                Ask,
                vec![PreserveDamage, Intentional, AsSeen, Proxy],
                true,
            );
        }
    } else if !has_depth {
        add(
            "coverage", s, "keyframes",
            "These views support visual review only. Supply registered poses and depth for measured surfaces.",
            RequestView, vec![AsSeen, Proxy], true,
        );
    }
    if let Some(d) = &obs.depth {
        if !legacy && has_depth && !d.supported() {
            add("support", s, "depth/patches", "Depth has metric units but too little independent surface support. Supply another view or keep a proxy.", RequestView, vec![Proxy], true);
        }
        if d.conflicts >= 8 && d.conflicts * 100 > d.compared {
            add(
                "depth_conflict", s, "depth/conflicts",
                "Previously observed surfaces project into free space. Review pose, motion and reflective surfaces.",
                ReviewConflict, vec![Proxy], true,
            );
        }
        for (index, r) in d.regions.iter().enumerate() {
            if r.hits == 0 {
                let msg = if r.rays == 0 {
                    "No sampled ray reached this region. Keep it unknown."
                } else {
                    "Rays crossed this region without observing a surface. Keep it unknown."
                };
                add(
                    &format!("unobserved.{}", r.region.id),
                    &r.region.id,
                    &format!("depth/regions/{index}"),
                    msg,
                    PreserveUnknown,
                    vec![],
                    false,
                );
            }
        }
    }
    for (id, d) in &answers.answers {
        let c = claims
            .iter_mut()
            .find(|c| c.id == *id)
            .ok_or_else(|| anyhow::anyhow!("unknown claim {id}"))?;
        ensure!(c.choices.contains(&d.choice), "invalid choice for {id}");
        match d.choice {
            SetWidth => {
                ensure!(
                    d.width_mm.is_some_and(|v| v.is_finite() && v > 0.),
                    "supply a positive width in millimetres"
                );
                width_mm = d.width_mm;
            }
            _ => ensure!(d.width_mm.is_none(), "width only applies to set_width"),
        }
        if d.choice == RelativeOnly {
            scale = Scale::Relative;
        }
        c.action = if d.choice == Proxy {
            PreserveUnknown
        } else {
            Proceed
        };
        c.blocking = false;
        c.decision = Some(d.clone());
    }
    if let Some(w) = width_mm {
        ensure!(w.is_finite() && w > 0., "invalid physical width");
        scale = Scale::UserWidth;
    }
    Ok(Interpretation {
        image_size,
        survey,
        marks: answers.marks.clone(),
        automatic: answers.automatic.clone(),
        schema: VERSION,
        evidence_id: answers.evidence_id.clone(),
        revision,
        source: obs.source,
        subject: s.clone(),
        width_mm,
        scale,
        frames: obs.frames.len(),
        keyframes: obs.keyframes.clone(),
        keyframe_ms: obs
            .keyframes
            .iter()
            .filter_map(|&i| obs.frames[i].time_ms)
            .collect(),
        duplicates: obs.frames.iter().filter(|f| f.duplicate).count(),
        low_detail: obs.frames.iter().filter(|f| f.low_detail).count(),
        review_ranges: review_ranges(obs),
        observed_joints: vec![],
        ready: !claims.iter().any(|c| c.blocking),
        claims,
    })
}

// Future boundary only. No adapters, invocation path, API keys or network dependencies.
// A proposal has no write capability and is never a measurement or accepted decision.
pub mod provider {
    use super::{Action, Choice};
    #[derive(serde::Serialize)]
    pub struct Request<'a> {
        pub revision: &'a str,
        pub claim_id: &'a str,
        pub allowed_choices: &'a [Choice],
        pub evidence_ids: &'a [String],
        pub metrics: &'a [(String, f64)],
    }
    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Proposal {
        pub revision: String,
        pub claim_id: String,
        pub evidence_ids: Vec<String>,
        pub suggested_action: Action,
        pub suggested_choice: Option<Choice>,
        pub rationale: String,
        pub confidence: Option<f64>,
        pub question: Option<String>,
    }
    pub trait DecisionProvider {
        type Error;
        fn propose(&self, request: Request<'_>) -> Result<Proposal, Self::Error>;
    }
}
