//! Editable character stage. Parent-first TRS channels use metres, seconds
//! and local YXZ degrees. Closed lofts and strokes share a periodic seam.
use super::*;
use glam::EulerRot;
use std::f64::consts::TAU;
type V=[f64;3];
#[derive(Deserialize)]
struct Sheet{
 duration:f64, #[serde(default)] fps:Option<u32>, nodes:Vec<Node>,
 #[serde(default)] materials:Vec<Value>, #[serde(default)] extras:Value,
}
#[derive(Deserialize)]
struct Node{
 id:String, parent:Option<String>, mesh:Option<Loft>, instance:Option<String>,
 camera:Option<f64>, p:Option<V>,r:Option<V>,s:Option<V>,
 #[serde(default)] keys:HashMap<String,Vec<[f64;4]>>,
 #[serde(default)] extras:Value,
}
#[derive(Deserialize)]
struct Loft{
 axis:String, rings:Vec<[f64;5]>, segments:Option<usize>,steps:Option<usize>,
 exponent:Option<f64>, material:usize, colors:Option<Vec<V>>,
}
fn hermite(a:f64,b:f64,u:f64,v:f64,t:f64)->f64{
 let t2=t*t; a+(b-a)*(3.-2.*t)*t2+t*(t-1.)*((t-1.)*u+t*v)
}
fn sample(keys:&[[f64;4]],t:f64)->V{
 let k=keys.partition_point(|x|x[0]<=t);
 if k==0||k==keys.len(){let a=keys[k.saturating_sub(1)];return [a[1],a[2],a[3]]}
 let a=keys[k-1];let b=keys[k];let dt=b[0]-a[0];
 // Monotone tangents avoid overshooting a contact, blink or locked pause.
 std::array::from_fn(|j|{
   let i=j+1;
   let slope=|n:usize| (keys[n+1][i]-keys[n][i])/(keys[n+1][0]-keys[n][0]);
   let tangent=|n:usize| if n==0||n+1==keys.len()||slope(n-1)*slope(n)<=0.{0.}else{2.*dt/(1./slope(n-1)+1./slope(n))};
   hermite(a[i],b[i],tangent(k-1),tangent(k),(t-a[0])/dt)
 })
}
fn rotation(r:V)->DQuat{ DQuat::from_euler(EulerRot::YXZ,r[1].to_radians(),r[0].to_radians(),r[2].to_radians()) }
fn shape(pack:&mut Pack,l:&Loft,remaining:&mut usize)->Result<usize>{
 let (m,n)=(l.steps.unwrap_or(4),l.segments.unwrap_or(32));
 ensure!((1..=32).contains(&m)&&(3..=128).contains(&n)&&l.rings.len()>=2,"invalid section count");
 let h=(l.rings.len()-1)*m;
 ensure!(n*(h+1)<=*remaining&&l.rings.iter().all(|r|r[3]>=0.&&r[4]>=0.),"stage surface budget or negative radius");
 *remaining-=n*(h+1);
 let exponent=l.exponent.unwrap_or(1.);
 ensure!((0.18..=3.).contains(&exponent),"invalid exponent");
 let curve=|k:usize|{
    let i=(k/m).min(l.rings.len()-2);
    let t=(k-i*m) as f64/m as f64;
    let a=l.rings[i];let b=l.rings[i+1];
    let c=l.rings[i.saturating_sub(1)];let d=l.rings[(i+2).min(l.rings.len()-1)];
    std::array::from_fn::<_,5,_>(|j|hermite(a[j],b[j],(b[j]-c[j])*0.5,(d[j]-a[j])*0.5,t))
 };
 let center=|k|{let a=curve(k);DVec3::new(a[0],a[1],a[2])};
 let mut points=vec![];let mut prev=DVec3::ZERO;let mut colors=vec![];
 for k in 0..=h{
   let r=curve(k);let p=center(k);
   let (u,v)=match l.axis.as_str(){
     "y"=>(DVec3::X,DVec3::Z),"x"=>(DVec3::Z,DVec3::Y),"z"=>(DVec3::Y,DVec3::X),
     "path"=>{
       let tangent=(center((k+1).min(h))-center(k.saturating_sub(1))).normalize_or_zero();
       ensure!(tangent.length_squared()>0.5,"degenerate path");
       let mut u=prev-tangent*prev.dot(tangent);
       if u.length_squared()<1e-8{u=tangent.any_orthonormal_vector()}
       prev=u.normalize();(prev,prev.cross(tangent))
     },
     _=>anyhow::bail!("unknown loft axis")
   };
   for j in 0..n{
     let a=TAU*j as f64/n as f64;
     let power=|v:f64|v.signum()*v.abs().powf(exponent);
     points.push(p+u*power(a.cos())*r[3].max(0.000001)+v*power(a.sin())*r[4].max(0.000001));
     if let Some(cs)=&l.colors{
       ensure!(cs.len()==l.rings.len(),"colour count");
       let t=(k%m)as f64/m as f64;
       colors.push(DVec3::from_array(cs[k/m]).lerp(DVec3::from_array(cs[(k/m+1).min(cs.len()-1)]),t).clamp(DVec3::ZERO,DVec3::ONE).to_array())
     }
   }
 }
 let mut normals=vec![DVec3::ZERO;points.len()];let mut indices=Vec::<u32>::new();
 let mut tri=|a:usize,b:usize,c:usize|{
   let normal=(points[b]-points[a]).cross(points[c]-points[a]).normalize_or_zero();
   for k in [a,b,c]{indices.push(k as u32);normals[k]+=normal}
 };
 for k in 0..h {for j in 0..n{
  let a=k*n+j;let b=k*n+(j+1)%n;
  tri(a,a+n,b);tri(b,a+n,b+n);
 }}
 for j in 1..n-1{tri(0,j,j+1);tri(h*n,h*n+j+1,h*n+j)}
 let (lo,hi)=extent(points.iter().copied());
 let pos=pack.floats(points.into_iter().map(|p|p.to_array()),"VEC3",true)?;
 pack.d["accessors"][pos]["min"]=json!(lo.as_vec3().to_array());
 pack.d["accessors"][pos]["max"]=json!(hi.as_vec3().to_array());
 let norm=pack.floats(normals.iter().map(|n|n.try_normalize().unwrap_or(DVec3::Y).to_array()),"VEC3",true)?;
 let mut attrs=json!({"POSITION":pos,"NORMAL":norm});
 if !colors.is_empty(){attrs["COLOR_0"]=json!(pack.floats(colors.into_iter(),"VEC3",true)?)}
 let ix=pack.bytes(indices.iter().flat_map(|x|x.to_le_bytes()).collect(),"SCALAR",indices.len(),5125,false)?;
 pack.push("meshes",json!({"primitives":[{"attributes":attrs,"indices":ix,"material":l.material}]}))
}
pub fn compile(input:&Value)->Result<(Vec<u8>,Value)>{
 let sheet:Sheet=serde_json::from_value(input.clone())?;
 let fps=sheet.fps.unwrap_or(48);
 ensure!((1..=120).contains(&fps)&&(0.0..=120.).contains(&sheet.duration)&&(1..=4096).contains(&sheet.nodes.len()),"stage budget");
 let mut pack=Pack{d:json!({"asset":{"version":"2.0","generator":"Bluedraft Film"},"scene":0,"scenes":[{"nodes":[]}],"buffers":[{}],"materials":sheet.materials,"extras":sheet.extras}),b:vec![]};
 let mut ids=HashMap::<String,usize>::new();let mut remaining=1_400_000;
 let n=(sheet.duration*fps as f64).round() as usize;
 let mut anim=json!({"name":"Performance","channels":[],"samplers":[]});
 let mut clock=None;
 for node in &sheet.nodes{
   ensure!(!node.id.is_empty()&&!ids.contains_key(&node.id),"duplicate name {}",node.id);
   let mut data=json!({"name":node.id,"translation":node.p.unwrap_or([0.;3]),"rotation":rotation(node.r.unwrap_or([0.;3])).to_array(),"scale":node.s.unwrap_or([1.;3])});
   if !node.extras.is_null(){data["extras"]=node.extras.clone()}
   if let Some(l)=&node.mesh{
    ensure!(l.material<sheet.materials.len()&&node.instance.is_none(),"invalid material or instance");
    data["mesh"]=json!(shape(&mut pack,l,&mut remaining)?)
   }
   if let Some(key)=&node.instance{
     data["mesh"]=pack.d["nodes"][*ids.get(key).context("unknown instance")?]["mesh"].clone();
     ensure!(data["mesh"].is_number(),"no instance geometry");
   }
   if let Some(fov)=node.camera{
     ensure!((1.0..=150.0).contains(&fov),"invalid field of view");
     data["camera"]=json!(pack.push("cameras",json!({"type":"perspective","perspective":{"yfov":fov.to_radians(),"znear":0.01,"zfar":1000.}}))?);
   }
   let i=pack.push("nodes",data)?;
   if let Some(parent)=&node.parent{
     let j=*ids.get(parent).context("parent must precede child")?;
     let obj=&mut pack.d["nodes"][j];
     if obj.get("children").is_none(){obj["children"]=json!([])}
     obj["children"].as_array_mut().unwrap().push(json!(i));
   }else{pack.d["scenes"][0]["nodes"].as_array_mut().unwrap().push(json!(i))}
   ids.insert(node.id.clone(),i);
   for (key,path) in [("p","translation"),("r","rotation"),("s","scale")]{
     let Some(keys)=node.keys.get(key)else{continue};
     ensure!(n>0&&!keys.is_empty()&&keys.windows(2).all(|w|w[0][0]<w[1][0]),"unordered keys on {}",node.id);
     let at=match clock{Some(v)=>v,None=>{
        let v=pack.floats((0..=n).map(|i|[sheet.duration*i as f64/n as f64]),"SCALAR",false)?;
        pack.d["accessors"][v]["min"]=json!([0]);pack.d["accessors"][v]["max"]=json!([sheet.duration as f32]);clock=Some(v);v
     }};
     let poses=(0..=n).map(|i|sample(keys,sheet.duration*i as f64/n as f64));
     let out=if key=="r"{
       let mut last=DQuat::IDENTITY;
       pack.floats(poses.map(|angles|{let q=rotation(angles);last=if q.dot(last)<0.{-q}else{q};last.to_array()}),"VEC4",false)?
     }else{pack.floats(poses,"VEC3",false)?};
     let k=anim["samplers"].as_array().unwrap().len();
     anim["samplers"].as_array_mut().unwrap().push(json!({"input":at,"output":out,"interpolation":"LINEAR"}));
     anim["channels"].as_array_mut().unwrap().push(json!({"sampler":k,"target":{"node":i,"path":path}}));
   }
 }
 if clock.is_some(){pack.d["animations"]=json!([anim])}
 let bytes=pack.finish()?;
 let report=json!({"status":"ok","nodes":ids.len(),"vertices":1_400_000-remaining,"model_digest":sha256_hex(&bytes)});
 Ok((bytes,report))
}
