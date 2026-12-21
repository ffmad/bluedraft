//! Emit a plain, editable Sculta library without executing a project.
use anyhow::{ensure, Context, Result};
use std::{fs::File, io::Write, path::Path};

/// XZ centreline extents. Walk each tangent and close the loop exactly.
fn rounded_frame(n: u32) -> String {
    let mut points = Vec::new();
    for corner in 0..4 {
        let (x, z) = [
            ("x0+cr", "z0+cr"),
            ("x1-cr", "z0+cr"),
            ("x1-cr", "z1-cr"),
            ("x0+cr", "z1-cr"),
        ][corner];
        for i in 0..=n {
            let angle = std::f64::consts::FRAC_PI_2 * (2.0 + corner as f64 + i as f64 / n as f64);
            points.push(format!(
                "({x}{:+.10}*cr,0,{z}{:+.10}*cr)",
                angle.cos(),
                angle.sin()
            ));
        }
    }
    points.push(points[0].clone());
    format!(
        "def bd_frame(x0,z0,x1,z1,cr,r,n=20) = tube([{}],r=r,segs=n)\n",
        points.join(",")
    )
}

pub fn write_silent(path: &Path, segments: u32) -> Result<()> {
    ensure!(
        (2..=32).contains(&segments),
        "choose 2 to 32 segments per rounded corner"
    );
    let mut source = include_str!("kit.sculta").to_owned();
    if !source.ends_with('\n') {
        source.push('\n');
    }
    source.push_str(&rounded_frame(segments));
    File::create_new(path)
        .with_context(|| format!("create a new geometry library at {}", path.display()))?
        .write_all(source.as_bytes())?;
    Ok(())
}

pub fn write(path: &Path, segments: u32) -> Result<()> {
    write_silent(path, segments)?;
    println!(
        "Saved {}. Add its project-relative path to [build].geometry_libraries.",
        path.display()
    );
    Ok(())
}
