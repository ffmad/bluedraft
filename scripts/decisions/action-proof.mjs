// Integration runner. The repair broker sees an allowed variable interval,
// never the independent stroke, hinge or fixed-object acceptance checks.
import assert from "node:assert/strict";
import {mkdtempSync,readFileSync,writeFileSync} from "node:fs";
import {tmpdir} from "node:os";
import {join,resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {spawnSync} from "node:child_process";
import {NodeIO} from "@gltf-transform/core";
const dir=mkdtempSync(join(tmpdir(),"bd-action-proof-"));
const root=resolve(process.argv[2]||"../bluedraft-companion");
const {repairIntent,probeRepair,assertRepairIntent}=await import(pathToFileURL(join(root,"server/repair-intent.mjs")));
const {agentTools}=await import(pathToFileURL(join(root,"server/agent-tools.mjs")));
const input=readFileSync(new URL("./fixtures/blocked-drawer.bp.toml",import.meta.url),"utf8");
const cli=process.env.BLUEDRAFT_BIN||"bluedraft";
const opened=performance.now(), report={dir,cli,checks:[],calls:0,provider:null,tokens:null,userActions:0};
function run(args,fails=false){
  const r=spawnSync(cli,args,{cwd:dir,encoding:"utf8",timeout:60000,maxBuffer:8e6});
  report.calls++;
  assert.ok(!r.error && r.status!==null && (fails?r.status!==0:r.status===0),args.join(" ")+" · "+(r.error||r.stderr.slice(-700)||r.stdout.slice(-300)));
  return r.stdout;
}
const write=(name,text)=>writeFileSync(join(dir,name),text);
console.error("Action proof in",dir);
const solve=name=>JSON.parse(run(["solve",name+".bp.toml"]));
function preview(name,text){
  // Compile the geometry without the rule only for the independent
  // negative-control measurement. verify-geo always receives the intact spec.
  write(name+".model.bp.toml",text.replace(/\[\[constraints\]\][\s\S]*?(?=\[\[parts\]\])/,""));
  run(["project","pack",name+".model.bp.toml","--out",name+".bdproject"]);
  run(["project","preview",name+".bdproject","--out",name+".preview"]);
  return name+".preview/model.glb";
}
const query=(name,steps)=>JSON.parse(run(["query",name+".bp.toml",JSON.stringify({query:"joint_sweep",joint_id:"travel",steps})]));
for(const h of [17,13.1,12.8,12]){
  const text=input.replace("rib_h = 17","rib_h = "+h),name="case"+h;
  write(name+".bp.toml",text);
  const violation=h>12.6;
  const result=solve(name);
  assert.equal(result.passed,!violation);
  run(["solve","--strict",name+".bp.toml"],violation);
  for(const steps of [10,700]){
    const q=query(name,steps);
    assert.equal(q.ok,!violation);
    assert.equal(q.data.continuous,true);
    assert.ok(Math.abs(q.data.min_clearance_actual-(13-h))<.0001);
    const expected=violation?12-Math.sqrt(.16-Math.max(0,13-h)**2):70;
    assert.ok(Math.abs(q.data.max_safe_state-expected)<1e-5);
  }
  const glb=preview(name,text);
  const args=["verify-geo",name+".bp.toml",glb,"--sweep-steps","12"];
  const check=JSON.parse(run(args));
  const sweep=check.sweep_checks.find(s=>s.joint_id==="travel");
  assert.equal(sweep.passed,!violation);
  if(violation)assert.ok(sweep.clearance_failure?.measured_gap<.4||sweep.first_collision_pair);
  if(h===12.8)assert.ok(check.defects.some(d=>d.category==="swept_clearance"));
  run([...args,"--strict"],violation);
  report.checks.push({h,pass:check.passed,pair:sweep.clearance_failure?.pair,coverage:sweep.clearance_coverage});
}
const intent=repairIntent(solve("case17"));
assert.ok(intent);
const repair=await probeRepair({variable:"rib_h",from:17,to:11,steps:8},async patch=>
  JSON.parse(run(["try","case17.bp.toml","rib_h="+patch.rib_h])));
assert.ok(repair.candidate);
// Exercise the ordinary MCP-backed inspector on a *failed* design. The
// preassembled mesh is the original geometry from the negative control.
write("case17_raw.glb",readFileSync(join(dir,"case17.preview/model.glb")));
const job={root:"case17.bp.toml",work:dir,request:{},audit:[]};
const broker=agentTools(job,{bin:cli,signal:new AbortController().signal});
const fromStudio=await broker.query({tool:"probe_repair",variable:"rib_h",from:17,to:11,steps:8});
assert.deepEqual(fromStudio,repair);
assert.deepEqual(job.motionIntent.guards,intent.guards);
assert.equal(readFileSync(join(dir,job.root),"utf8"),input);
report.studio={calls:job.audit.map(a=>a.tool),unchanged:true,protectedJoints:job.motionIntent.guards.map(g=>g.id)};
report.repair=repair;
write("edited.bp.toml",input.replace("rib_h = 17","rib_h = "+repair.candidate.rib_h));
assertRepairIntent(solve("edited"),intent);
write("shortcut.bp.toml",input.replace("0,70","0,10"));
assert.throws(()=>assertRepairIntent(solve("shortcut"),intent),/protected/);
const good=readFileSync(join(dir,"edited.bp.toml"),"utf8");
const hinge=good.replace('kind = "slide"','kind = "hinge"').replace("0,0,1]","0,1,0]").replace("0,20,-35]\nobstacles","-48,20,-35]\nobstacles").replace("0,70","0,30");
write("door.bp.toml",hinge);
const io=new NodeIO();
function point(doc,id){
  const node=doc.getRoot().listNodes().find(n=>n.getName()===id);
  assert.ok(node?.getMesh(),"missing "+id);
  const prim=node.getMesh().listPrimitives()[0], p=prim.getAttribute("POSITION");
  const lo=p.getMin([]),hi=p.getMax([]),m=node.getWorldMatrix();
  const xyz=lo.map((x,i)=>(x+hi[i])/2);
  return [0,1,2].map(i=>1000*(m[12+i]+xyz.reduce((a,x,j)=>a+x*m[4*j+i],0)));
}
const distance=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
for(const [name,expected] of [["edited",70],["door",96*Math.sin(Math.PI/12)]]){
  const spec=name+".bp.toml",file=name+".glb";
  run(["solve",spec,"--strict"]);
  run(["project","pack",spec,"--out",name+".bdproject"]);
  run(["project","preview",name+".bdproject","--out",name+".preview"]);
  const raw=name+".preview/model.glb";
  run(["verify-geo",spec,raw,"--strict"]);
  run(["animate",spec,raw,"--out",file]);
  const poses=[];
  for(const t of [0,.9,1.8,0,.98,1.8]){
    const out=name+"-"+poses.length+".glb";
    run(["sample",file,"--clip","joint_travel","--time",String(t),"--out",out]);
    const d=await io.read(join(dir,out));
    poses.push({tray:point(d,"tray"),fixed:point(d,"plinth")});
  }
  const displacements=poses.map(p=>distance(p.tray,poses[0].tray));
  for(const [i,x] of displacements.entries()){
    assert.ok(Math.abs(x-(i%3===1?expected:0))<.02,name+" endpoint "+i+" = "+x);
    assert.ok(distance(poses[i].fixed,poses[0].fixed)<.001);
  }
  report.checks.push({name,displacements});
}
// Send real solved blueprints and native receipts through the same Brain
// ingestion path as Studio. Synthetic case labels never guide repair search.
async function checkMemory(brainRoot){
  const {DesignBrain}=await import(pathToFileURL(join(brainRoot,"src/brain.mjs")));
  const scope="drawer-proof";
  const db=new DesignBrain(join(dir,"memory"));
  const results=[];
  try{
    const measure=(name,glb)=>({blueprint:solve(name),
      geoReport:JSON.parse(run(["verify-geo",name+".bp.toml",glb]))});
    const bad=measure("case12.8","case12.8.preview/model.glb");
    const changed=[
      ["no-rule",good.replace(/\[\[constraints\]\][\s\S]*?(?=\[\[parts\]\])/,"").replace("min_clearance = 0.4","")],
      ["reduced",good.replaceAll("= 0.4","= 0.1")],
      ["reduced-explicit-with-original-default",good.replace("min_gap = 0.4","min_gap = 0.1")],
      ["rotated-axis",good.replace("axis = [0,0,1]","axis = [1,0,0]")],
      ["shifted",good.replace("0,70","10,80")],
      ["shortened",good.replace("0,70","0,10")],
      ["lost-obstacle",good.replace('["rib","plinth"]','["plinth"]')],
      ["repaired",good],
    ];
    for(const [id,text] of changed){
      const projectId="drawer-"+id;
      const ingest=(number,payload)=>db.ingestProject({projectId,name:projectId,workspace:scope,
        category:"mechanism",iteration:{number,projectId},...payload},{scope});
      const evidence=result=>result.evidenceRecords.find(r=>r.causeKey==="geo:swept-clearance:travel");
      assert.equal(evidence(ingest(1,bad))?.status,"open");
      write(id+".bp.toml",text);
      run(["project","pack",id+".bp.toml","--out",id+".bdproject"]);
      run(["project","preview",id+".bdproject","--out",id+".preview"]);
      const current=measure(id,id+".preview/model.glb");
      assert.ok(current.geoReport.passed);
      const event=evidence(ingest(2,current));
      const status=event?.status;
      results.push({id,status,witness:event?.witness?.kind});
      assert.equal(status,id==="repaired"?"historical":"needs_recheck",JSON.stringify(results));
      if(id==="repaired"){
        assert.equal(event.witness.requiredGap,.4);
        assert.equal(event.witness.stroke,70);
      }
    }
  }finally{db.close();}
  return results;
}
report.history=await checkMemory(resolve(process.argv[3]||join(root,"../bluedraft-brain")));
report.elapsedMs=performance.now()-opened;
write("proof.json",JSON.stringify(report,null,2));
console.log(JSON.stringify(report));
