//! Local conversions. Inputs can come from disk or a bounded pipe. No part of
//! the input names an output file, and existing files are never replaced.
use anyhow::{ensure, Context, Result};
use bluedraft_core::{fbx_intake, schema, solve, step_analytic};
use serde_json::{json, Value};
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}};

fn input(path: Option<PathBuf>, limit:u64) -> Result<Vec<u8>> {
    let r: Box<dyn Read> = match path {
        Some(p) => {
            ensure!(p.is_file(), "expected a regular file");
            Box::new(fs::File::open(p)?)
        }
        None => Box::new(std::io::stdin()),
    };
    let mut data=Vec::new();
    r.take(limit + 1).read_to_end(&mut data)?;
    ensure!(data.len() as u64 <= limit, "input exceeds the byte limit");
    Ok(data)
}

fn save(path:&Path, data:&[u8])->Result<()>{
    let mut out=fs::OpenOptions::new().create_new(true).write(true).open(path)
        .with_context(|| format!("choose a new output file at {}",path.display()))?;
    out.write_all(data)?;
    out.flush()?;
    Ok(())
}

pub fn intake(path:Option<PathBuf>, out:Option<PathBuf>)->Result<()>{
    let bytes=input(path,128*1024*1024)?;
    let (glb,report)=fbx_intake::import_fbx_bytes(&bytes)?;
    ensure!(glb.len()<=256*1024*1024,"GLB exceeds conversion limit");
    if let Some(dest)=out {
        ensure!(report.losses.iter().all(|x|x.severity!="error"),"intake has blocking errors");
        save(&dest,&glb)?;
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

pub fn sketch(path:Option<PathBuf>, id:Option<String>, out:Option<PathBuf>, with_step:bool)->Result<()>{
    let bytes=input(path,1024*1024)?;
    let spec=schema::parse_blueprint_toml(std::str::from_utf8(&bytes)?)?;
    ensure!(!spec.sketches.is_empty()&&spec.sketches.len()<=16,"supply 1–16 sketches in the blueprint");
    for s in &spec.sketches{
        ensure!(s.points.len()<=96&&s.constraints.len()<=256&&s.lines.len()+s.arcs.len()+s.circles.len()<=256,
            "sketch exceeds the local solve budget");
    }
    let solved=solve::solve_blueprint(&spec)?;
    let mut res=json!({"schema":"bluedraft.sketch-report.v1","units":solved.units,
        "source_sha256":bluedraft_core::digest::sha256_hex(&bytes),
        "sketches":solved.sketches,"mates":solved.mates});
    if with_step || out.is_some() {
        ensure!(solved.mates.iter().all(|m|m.passed),"resolve the failed mates before exporting STEP");
        let s=match id {
            Some(ref name)=>solved.sketches.iter().find(|v| &v.id==name).context("unknown sketch id")?,
            None=>{ensure!(solved.sketches.len()==1,"select one sketch with --id");&solved.sketches[0]}
        };
        ensure!(s.status=="fully_constrained"&&s.dof==0&&s.max_residual<=1e-6,
            "resolve the remaining constraints before exporting STEP");
        ensure!(s.plane=="xy","analytic export currently supports the XY plane");
        ensure!(s.id.len()<=80&&s.id.chars().all(|v|v.is_ascii_alphanumeric()||"_-.".contains(v)),"invalid part name");
        let expected=s.net_area*s.extrude_depth.context("provide extrude_depth")?*solved.units.to_mm().powi(3);
        ensure!(expected>0.0&&expected.is_finite(),"invalid solid volume");
        let step=step_analytic::export_sketch_analytic_step(s,solved.units,&s.id)?;
        let audit=step_analytic::audit_analytic_step(&step,Some(expected))?;
        ensure!(audit.passed&&audit.volume_rel_error.is_some_and(|e|e.abs()<=1e-6),
            "STEP sewing or volume check failed: {:?}",audit.notes);
        res["export"]=json!({"id":s.id,"sha256":bluedraft_core::digest::sha256_hex(step.as_bytes()),"audit":audit});
        if let Some(dest)=out{save(&dest,step.as_bytes())?;}
        if with_step{res["step"]=Value::String(step);}
    }
    println!("{}",serde_json::to_string(&res)?);
    Ok(())
}
