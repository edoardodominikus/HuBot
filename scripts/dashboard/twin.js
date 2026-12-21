// The camera page is the only host. This observer uses GET and never polls a control heartbeat.
(() => {
  const el = id => document.getElementById("tt" + id)
  const panel = document.getElementById("twin")
  const canvas = el("Canvas"), ctx = canvas.getContext("2d")
  const source = el("Source"), view = el("View"), inspect = el("Inspect"), slider = el("Time")
  const frame = document.getElementById("frame")
  const colors = {left:"#70ddff",right:"#ffae77",depth:"#54c7ec",moge:"#db9ffc",fused:"#75e7ae",
    lower:"#37c0a7",upper:"#bbf5a7",yolo:"#ffe391",sam:"#ff93d5",ghost:"#c6b9ff",plan:"#ffc55f",trace:"#84effc",turn:"#ff9bd8",going:"#ffe14d",person:"#ff6fd0"}
  const rowColors=["#ffd593","#ffb2cf","#dfcaff","#8eebe0","#dce8e5"]
  const ownerName=seat=>meta.seats?.[seat]??"Shared"
  const rowColor=seat=>rowColors[seat??4]
  const layers = {}
  for (const [id,title,on] of [
    ["depth","Native depth",true],["moge","MoGe 2"],["fused","Fused"],["sam","SAM 3",true],
    ["yolo","YOLO",true],["labels","Labels",true],["lower","Lower",true],["upper","Upper",true],
    ["cells","Printed zones",true],["left","Left arm",true],["right","Right arm",true],
    ["boxes","MJCF boxes",true],["ghost","Command",true],["plan","Pick preview",true],["trace","Reply path",true],["turn","Arm path and turn",true],
    ["axes","Origin",true],["bases","Bases"],["joints","Joint frames"],["tcp","TCP",true],
    ["frusta","Cameras"],["marker","Marker",true],["errors","Residuals",true],["spread","Depth spread"]
  ]) {
    const label=document.createElement("label"), box=document.createElement("input")
    box.type="checkbox"; box.checked=!!on; layers[id]=box
    box.onchange=redraw
    label.style.color=colors[id]||""
    label.append(box," "+title); el("Layers").append(label)
  }
  for(const [key,name] of Object.entries({orbit:"Orbit",top:"Top",side:"Side",focusL:"Left base",focusR:"Right base",
    rgb:"RGB overlay",depth:"Depth camera",left:"Left wrist",right:"Right wrist"})) view.add(new Option(name,key))
  const enabled=k=>layers[k].checked
  const identity=[[1,0,0],[0,1,0],[0,0,1]]
  const add=(a,b)=>a.map((v,i)=>v+b[i])
  const rotate=(R,p)=>R.map(row=>row[0]*p[0]+row[1]*p[1]+row[2]*p[2])
  const stamp=t=>t==null?"unknown":t.toFixed(1)+" mm"
  let meta, state, data, paused, preview, motionNow=()=>null, started=false, busy=false, dirty=true, previous, serial=0
  let yaw=.53, pitch=.94, zoom=1, dx=0, dy=0, focus=[0,0,42], hits=[], selected
  let cloud={}, photo=null, photoKey="", drawPending=false, startDrag=null, timer, lastRequest=0
  let currentAsset=null, lastAgeAt=0
  let encoderFrame=null, encoderAt=0, polling=false
  const opticalView=()=>["rgb","depth","left","right"].includes(view.value)
  const liveFK=()=>meta?.dual_feedback&&!meta.replay&&["live","fusion"].includes(source.value)&&!opticalView()
  function visibleArms(){
    if(!liveFK())return state?.arms||{}
    const arms={}, elapsed=performance.now()-encoderAt
    for(const [side,p] of Object.entries(encoderFrame?.arms||{})){
      const age_ms=p.age_ms+elapsed
      if(age_ms>=0&&age_ms<500)arms[side]={...p,age_ms:Math.round(age_ms)}
    }
    return arms
  }
  function showEncoders(){
    const bar=el("Encoders")
    bar.hidden=!liveFK()||paused()
    if(bar.hidden)return
    const arms=visibleArms()
    for(const name of ["Left","Right"]){
      const p=arms[name.toLowerCase()]
      el(name).textContent=name+"　"+(p?p.tcp_mm.map(x=>x.toFixed(1)).join(", ")+
        "　·　Gap "+stamp(p.tip_gap_mm)+"　·　"+p.age_ms+" ms　·　"+p.source:"No fresh sample")
    }
  }
  async function pollEncoders(){
    if(!panel.open||document.hidden||!liveFK()||paused()){
      encoderFrame=null
      if(panel.open)showEncoders()
      return
    }
    showEncoders()
    if(polling){
      if(encoderFrame){redraw();details()}
      return
    }
    polling=true
    const start=performance.now(), n=serial
    try{
      const r=await fetch("twin/arms",{cache:"no-store",signal:AbortSignal.timeout(500)})
      const next=r.ok?await r.json():null
      encoderFrame=next?.version===meta.version&&n===serial?next:null
      encoderAt=start
    }catch{encoderFrame=null}
    finally{
      polling=false
      if(panel.open&&liveFK()&&!paused()){
        showEncoders();redraw()
        if(["Summary","left","right"].includes(inspect.value))details()
      }
    }
  }
  function reset(){
    yaw=.53; pitch=.94; zoom=1; dx=dy=0; focus=[0,0,42]
    if(view.value==="top"){yaw=0;pitch=Math.PI/2}
    if(view.value==="side"){yaw=Math.PI/2;pitch=.12}
    if(view.value.startsWith("focus")){
      const side=view.value==="focusL"?"left":"right"
      const base=meta?.manifest.arms[side]?.base_mm
      if(base){focus=add(base,[90,0,95]);zoom=1.45}
    }
    redraw()
  }
  async function get(route,binary=false){
    const r=await fetch("twin/"+route,{cache:"no-store",signal:AbortSignal.timeout(15000)})
    if(!r.ok)throw Error((await r.json()).error||"Evidence unavailable")
    return binary?r.arrayBuffer():r.json()
  }
  const isRun=()=>source.value.startsWith("run/")
  const run=()=>meta.runs[Number(source.value.split("/")[1])]
  const keys=()=>isRun()?run().events:source.value==="archive"?meta.archive:data.available||[]
  const firstFusion=()=>meta.archive.find(key=>data.scanned?.includes(key))||meta.archive[0]
  const route=()=>isRun()?source.value+"/"+slider.value:
    meta.replay?"frame"+(frame.value?"/"+frame.value:""):source.value
  function timeline(){
    el("Timeline").hidden=!meta.replay
    if(!meta.replay)return
    const list=keys()
    slider.max=Math.max(0,list.length-1)
    if(!isRun())slider.value=frame.value?Math.max(0,list.indexOf(frame.value)):slider.max
    const i=Number(slider.value), entry=list[i]
    el("Label").textContent=(i+1)+" / "+list.length+"　"+(isRun()?entry.t+" s · "+entry.label:entry)
    el("Prev").disabled=i===0
    el("Next").disabled=i===list.length-1
  }
  function seek(){
    if(!isRun()){
      frame.value=keys()[Number(slider.value)]
      frame.dispatchEvent(new Event("change"))
    }
    timeline(); request()
  }
  function request(){
    serial++; dirty=true
    el("Status").textContent="Loading observation…"
    state=null; redraw()
    clearTimeout(timer); timer=setTimeout(refresh,30)
  }
  slider.onchange=seek
  slider.oninput=()=>{el("Label").textContent=(+slider.value+1)+" / "+keys().length}
  el("Prev").onclick=()=>{slider.stepDown();seek()}
  el("Next").onclick=()=>{slider.stepUp();seek()}
  source.onchange=()=>{
    selected=null;inspect.value="Summary"
    if(isRun())slider.value=run().first_reply
    if(source.value==="archive")frame.value=firstFusion()
    timeline(); request()
  }
  view.onchange=()=>{reset();showEncoders();details()}; el("Reset").onclick=reset
  inspect.onchange=()=>{selected=null;details();redraw()}
  frame.addEventListener("change",()=>{
    if(!meta||!meta.replay||isRun())return
    if(!meta.archive.includes(frame.value))source.value="frame"
    timeline();request()
  })
  function details(){
    if(!state)return
    const s=state,m=meta.manifest,a=m.arms, arms=visibleArms()
    let title="",value=null
    const key=inspect.value
    const board=(s.discard_board||[]).map(r=>ownerName(r.seat)+" · "+r.slot+" · "+r.face+" · "+Math.round(r.confidence*100)+"%")
    const changes=(s.review?.changes||[]).map(c=>ownerName(c.row_owner)+" · "+c.slot+" "+c.change)
    const rowBar=el("Rows")
    if(rowBar)rowBar.hidden=!meta.discard_seats||!s.cells||!Object.keys(s.cells).length
    if(key==="Selection"){
      const item=hits.find(h=>h.key===selected)
      title=item?.key||"Select a joint, a tile or a wall slot."
      value=item?.object
    }else if(key==="Calibration"){
      title="Survey "+m.files.pose.sha256.slice(0,12)+"\nRegistration RMS "+(s.registration?.rms_px?.toFixed(3)??"unknown")+" px\nIndependent TCP "+(meta.tcp_summary?"report loaded":"error unknown")
      value={version:meta.version,registration:s.registration,marker:s.marker,cameras:s.cameras,
        detector:s.weights,perception_archive:s.archive_sha256,arm_log:s.events_sha256,tcp_summary:meta.tcp_summary,...m}
    }else if(key==="Game"){
      title=s.confirmed?"Confirmed through "+s.confirmed.observation:"No confirmed event at this observation"
      title+="\n"+[...board,...changes].join("\n")
      value={automatic:s.flow,stable_discard_cells:s.discard_board,proposal:s.proposal,review:s.review,recent_reviews:s.recent_reviews,recent:s.recent_proposals,claim_window:s.cooperation?.claim_window,tracking:s.track_hint,confirmed:s.confirmed}
    }else if(key==="Execution"){
      title=s.stage||"Read only. No execution authority."
      value={sync:s.sync,supervisor:s.authorization,arm:s.assigned,task:s.cooperation||s.confirmed?.coordinator,simulation:s.simulation}
    }else if(key==="left"||key==="right"){
      const p=arms[key]
      title=p?"Encoder FK · "+p.tcp_mm.map(stamp).join(", ")+"\nTip gap "+stamp(p.tip_gap_mm)+"\nCommand error "+stamp(p.tracking_mm):"No matched encoder sample"
      value={source:p?.source,age_ms:p?.age_ms,time_ns:p?.time_ns,stamp_ns:p?.stamp_ns,status:p?.blocks,
        unaligned:p?.unaligned,rgb_skew_ms:p?.rgb_skew_ms,tcp_validation:p?.tcp_validation,tcp_mm:p?.tcp_mm,rotation:p?.rotation,approach:p?.approach,
        moving_tip_mm:p?.moving_tip_mm,command_mm:p?.command?.tcp_mm,observed_tcp_mm:p?.independently_observed_tcp_mm,
        positions:p?.joints,calibration:a[key],unavailable:m.unavailable[key]}
    }else{
      const count=Object.values(s.walls).filter(w=>w.height!=null).length
      const summary=p=>p?(p.unaligned?"Unaligned FK ":"Encoder FK ")+p.tcp_mm.map(x=>x.toFixed(1)).join(", ")+" mm":"No aligned sample"
      title=[s.run||"Table coordinates · mm",s.stage||"",s.stamp_ns?"Host time "+s.stamp_ns+" ns":"",
        "Left　"+summary(arms.left),"Right　"+summary(arms.right),
        "Wall　"+count+" of 40 slots estimated","YOLO　"+s.tiles.filter(t=>t.visibility==="observed").length+" candidates",
        s.confirmed?"Game　"+s.confirmed.state?.phase:"Game　Unconfirmed",
        s.flow?"Follow　"+s.flow.text:"",s.flow?.hint||"",s.flow?.task?"HuBot task　"+s.flow.task.steps.join(", then "):"",
        s.sync?"Camera spread　"+s.sync.camera_span_ms.toFixed(1)+" ms":"",
        ...board,...changes,s.proposal?.event||s.review?.event||"",Object.values(s.arms).some(a=>a.tcp_validation)?"Independent TCP　Reviewed":"Independent TCP　Unknown","Motion　Read only"].filter(Boolean).join("\n")
      value={cloud_points:s.cloud,marker_rms_px:s.marker?.rms_px,source_times_ns:s.arrivals_ns,
        proposal:s.proposal,review:s.review,controller:s.authorization.blocks,calibration:meta.version.slice(0,16)}
    }
    el("Detail").textContent=title
    el("Json").textContent=value?JSON.stringify(value,(k,v)=>typeof v==="number"&&!Number.isInteger(v)?+v.toFixed(5):v,2):""
  }
  function redraw(){
    if(drawPending)return
    drawPending=true
    requestAnimationFrame(()=>{drawPending=false;draw()})
  }
  function draw(){
    if(!panel.open)return
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(devicePixelRatio,2)
    if(!w||!h)return
    const t=performance.now()
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);hits=[]
    if(!state)return
    const s=state, mode=view.value, optical=["rgb","depth","left","right"].includes(mode)
    const camera=s.cameras[mode]
    if(optical&&!camera){
      el("Status").textContent="No timestamp matched camera pose for this view."
      return
    }
    const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch)
    const scale=zoom*Math.min(w,h)/790
    const [iw,ih]=camera?.size_px||[1,1], k=Math.min(w/iw,h/ih)*zoom
    const pixel=([x,y])=>[w/2+dx+(x-iw/2)*k,h/2+dy+(y-ih/2)*k]
    function project(p){
      if(!optical){
        const x=p[0]-focus[0],y=p[1]-focus[1],z=p[2]-focus[2]
        return [w/2+dx+scale*(sy*x-cy*y),h/2+dy-scale*(sp*(cy*x+sy*y)+cp*z)]
      }
      const R=camera.rotation,o=camera.origin_mm
      const X=p[0]-o[0],Y=p[1]-o[1],Z=p[2]-o[2]
      const q=i=>R[0][i]*X+R[1][i]*Y+R[2][i]*Z
      const z=q(2)
      if(z<=1)return null
      const x=q(0)/z,y=q(1)/z,r=x*x+y*y
      if(r>5)return null
      const [a,b,c,d,e]=camera.distortion,K=camera.K
      const f=1+r*(a+r*(b+r*e))
      return pixel([K[0][0]*(x*f+2*c*x*y+d*(r+2*x*x))+K[0][2],K[1][1]*(y*f+c*(r+2*y*y)+2*d*x*y)+K[1][2]])
    }
    let imageRoute=null
    if(optical&&mode!=="depth"&&(s.asset||camera.asset)){
      const token=mode==="rgb"?s.asset:camera.asset
      if(token)imageRoute="twin/"+mode+"/"+token
    }
    if(photoKey!==imageRoute){
      photoKey=imageRoute;photo=null
      if(imageRoute){
        const img=new Image()
        img.onload=()=>{if(photoKey===imageRoute){photo=img;redraw()}}
        img.onerror=()=>{if(photoKey===imageRoute)el("Status").textContent="Source image unavailable"}
        img.src=imageRoute
      }
    }
    if(photo){
      const [x,y]=pixel([0,0]);ctx.globalAlpha=.76;ctx.drawImage(photo,x,y,iw*k,ih*k);ctx.globalAlpha=1
    }
    function line(points,color,width=1,fill=null){
      if(points.length<2||points.some(p=>!p))return
      ctx.beginPath();ctx.moveTo(...points[0])
      for(let i=1;i<points.length;i++)ctx.lineTo(...points[i])
      if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill()}
      ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke()
    }
    const path=(pts,...opts)=>line(pts.map(project),...opts)
    function dot(p,r,color){
      if(!p)return
      ctx.fillStyle=color;ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);ctx.fill()
    }
    function label(p,text,color){
      if(!p)return
      ctx.font="600 12px system-ui"
      ctx.fillStyle="#091a15dc";ctx.fillRect(p[0]+4,p[1]-13,ctx.measureText(text).width+7,17)
      ctx.fillStyle=color;ctx.fillText(text,p[0]+7,p[1])
    }
    function hit(p,key,object){
      if(!p)return
      hits.push({p,key,object})
      if(key===selected){dot(p,8,"#fff");label(p,key,"#fff")}
    }
    function axes(origin,R=identity,len=35){
      for(let i=0;i<3;i++)path([origin,add(origin,R.map(row=>row[i]*len))],["#ff837c","#a4ed75","#7abaff"][i],2)
    }
    function box(center,size,R,color,fill){
      const corners=[-1,1].map(z=>[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y])=>
        add(center,rotate(R,[x*size[0]/2,y*size[1]/2,z*size[2]/2]))))
      for(const row of corners)path([...row,row[0]],color,1,fill)
      for(let i=0;i<4;i++)path([corners[0][i],corners[1][i]],color)
    }
    const table=[[-275,-275,0],[-275,275,0],[275,275,0],[275,-275,0]]
    path([...table,table[0]],"#6aa48b",1.5,optical?null:"#12372c")
    if(enabled("cells"))for(const [name,[x,y,u,v]] of Object.entries(s.cells)){
      const corners=[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]].map(([i,j])=>[x+i*u/2,y+j*v/2,0])
      if(Object.hasOwn(meta.discard_seats||{},name)){
        const seat=meta.discard_seats[name], color=rowColor(seat)
        const tile=s.discard_board?.find(d=>d.slot===name)
        const active=s.proposal?.slot===name||s.review?.changes?.some(c=>c.slot===name)
        path(corners,color+(active?"ff":"bb"),active?2.5:1,color+(tile?"60":"19"))
        hit(project([x,y,0]),name+" · "+ownerName(seat),{slot:name,assigned_seat:seat,
          player:ownerName(seat),stable_observation:tile||null,center_mm:[x,y]})
      }else path(corners,name.startsWith("W")?"#7ed5aa99":"#79a89266")
    }
    if(!photo)for(const [name,points] of Object.entries(cloud)){
      if(!enabled(name))continue
      ctx.fillStyle=colors[name]+"99"
      for(let i=0;i<points.length;i+=3){
        const p=project([points[i],points[i+1],points[i+2]])
        if(p)ctx.fillRect(p[0],p[1],2,2)
      }
    }
    if(enabled("axes")){
      axes([0,0,0],identity,68)
      for(let i=0;i<3;i++)label(project(identity[i].map(v=>v*70)),"XYZ"[i],"#dcfff1")
    }
    if(enabled("marker")&&s.marker){
      path([...s.marker.table_mm,s.marker.table_mm[0]],"#ffcf86",2)
      if(enabled("errors")&&s.marker.measured_mm)s.marker.measured_mm.forEach(([x,y],i)=>{
        const p=mode==="rgb"?pixel(s.marker.measured_px[i]):project([x,y,0])
        line([project(s.marker.table_mm[i]),p],"#ff746b",3);dot(p,3,"#ff746b")
      })
    }
    for(const [key,row] of Object.entries(s.walls)){
      const [x,y,u,v]=s.cells[key], fit=row.fit
      for(let i=1;i<=row.height;i++){
        const layer=i===1?"lower":"upper"
        if(!enabled(layer))continue
        const fitted=enabled("sam")&&fit?.layers===i
        const a=fitted?fit.yaw_deg*Math.PI/180:0
        const center=[...(fitted?fit.xy:[x,y]),14*i-7]
        const R=[[Math.cos(a),-Math.sin(a),0],[Math.sin(a),Math.cos(a),0],[0,0,1]]
        box(center,[u,v,14],R,colors[layer],colors[layer]+"40")
        if(fitted)dot(project(add(center,[0,0,7])),3,colors.sam)
      }
      const p=project([x,y,14*(row.height||0)])
      if(row.conflict)dot(p,6,"#ff716b")
      if(enabled("labels")&&row.height!==0)label(p,key+(row.height==null?" ?":""),"#bcfbd9")
      hit(p,key,{slot:key,face:null,center_reference_mm:[x,y],...row})
    }
    if(enabled("sam")&&mode==="rgb")for(const tile of s.segmentation)line(tile.poly.map(pixel),colors.sam,2)
    if(enabled("yolo"))for(const item of s.tiles){
      const fresh=item.visibility==="observed",color=fresh?colors.yolo:"#afb8b5"
      const p=mode==="rgb"?pixel(item.uv):item.point_mm&&project(item.point_mm)
      if(!p||(!fresh&&optical))continue
      if(mode==="rgb"){
        const [l,t,r,b]=item.box
        line([[l,t],[r,t],[r,b],[l,b],[l,t]].map(pixel),color)
      }
      if(enabled("spread")&&item.depth&&item.point_mm){
        const d=item.depth.spread_mm/2
        path([-d,d].map(z=>add(item.point_mm,[0,0,z])),color,3)
      }
      dot(p,3,color)
      if(enabled("labels"))label(p,(fresh?"":"? ")+item.face,color)
      hit(p,"Tile "+item.id,item)
    }
    if(enabled("bases"))for(const a of Object.values(meta.manifest.arms))axes(a.base_mm)
    for(const [side,a] of Object.entries(visibleArms())){
      if(!enabled(side)||a.unaligned)continue
      const color=colors[side], joints=Object.entries(a.joints)
      if(enabled("trace"))path(a.trace_mm||[],colors.trace,2)
      if(enabled("ghost")&&a.command)for(const b of a.command.boxes)box(b.center,b.size,b.rotation,colors.ghost,"#b4abff15")
      if(enabled("boxes"))for(const b of a.boxes)box(b.center,b.size,b.rotation,color,color+"35")
      path([meta.manifest.arms[side].base_mm,...joints.map(([,j])=>j.anchor_mm)],color,4)
      for(const [name,j] of joints){
        const p=project(j.anchor_mm)
        dot(p,5,color)
        if(enabled("joints"))axes(j.anchor_mm,j.rotation,22)
        hit(p,side+" "+name,{...meta.manifest.arms[side].joints[name],...j,blocks:a.blocks})
      }
      if(enabled("tcp")){
        axes(a.tcp_mm,a.rotation);dot(project(a.tcp_mm),5,"#fff")
        if(a.moving_tip_mm){
          dot(project(a.moving_tip_mm),4,color)
          path([a.tcp_mm,a.moving_tip_mm],color,2)
        }
        label(project(a.tcp_mm),side+" FK",color)
        if(a.independently_observed_tcp_mm){
          const point=a.independently_observed_tcp_mm
          path([a.tcp_mm,point],"#ff93d5",3)
          dot(project(point),5,"#ff93d5")
          label(project(point),side+" observed · "+stamp(a.tcp_validation.distance_mm),"#ff93d5")
        }
        hit(project(a.tcp_mm),side+" TCP",{...a,boxes:undefined,trace_mm:undefined})
      }
    }
    if(enabled("frusta"))for(const cam of Object.values(s.cameras)){
      axes(cam.origin_mm,cam.rotation)
      for(const p of cam.frustum_mm)path([cam.origin_mm,p],"#8ebaff")
      path([...cam.frustum_mm,cam.frustum_mm[0]],"#8ebaff")
    }
    // Arm path and turn (2026-12-19, operator: "give visualization inside the 3d map trajectory"). From the motion status:
    // 1. each run's jaw tip path, made of the goals as they were sent to the arm (grasp_tile.note_goal). Older runs
    //    thin, the newest in its arm colour, the motion going now thick yellow with its end marked.
    // 2. the running turn's route: wall slot, B, flip spot F, the hand's free cell, DH01, the river cell.
    // 3. a pink arrow when the turn asks a person to move a tile: from where it is to where it goes.
    function turnLayer(m){
      if(!m)return
      const t=m.turn,run=t?.run
      const at=name=>{
        if(!name)return null
        if(name==="B"&&t?.shared_mm)return t.shared_mm
        if(name==="F"&&t?.flip_mm)return t.flip_mm
        const c=s.cells[name];return c?[c[0],c[1]]:null
      }
      const lift=(xy,z)=>xy&&[xy[0],xy[1],z]
      const paths=(m.paths||[]).filter(p=>p.survey===meta.manifest.files.pose.sha256&&p.map_file===meta.manifest.files[p.arm+"_map"]?.path)
      paths.forEach((p,i)=>{
        const newest=i===paths.length-1,pts=p.path_mm
        if(!newest){ctx.globalAlpha=.45;path(pts,colors[p.arm]||colors.turn,1.5);ctx.globalAlpha=1;return}
        const k=Math.max(0,pts.length-1-(p.active?p.leg:0))
        path(pts.slice(0,k+1),colors[p.arm]||colors.turn,2.5)
        for(const q of pts)dot(project(q),2,colors[p.arm]||colors.turn)
        if(p.active&&k<pts.length-1){
          path(pts.slice(k),colors.going,4)
          const end=project(pts[pts.length-1]);dot(end,6,colors.going);label(end,p.arm+" arm going here",colors.going)
        }else if(pts.length)label(project(pts[pts.length-1]),p.arm+" · "+p.mode+(p.active?"":" · done"),colors[p.arm]||colors.turn)
      })
      if(run?.active){
        const fromHand=run.choice?.source==="hand"
        const stops=[[run.slot,run.slot+(run.layer?" "+run.layer:"")],...(run.arm==="right"?[["B","B buffer"]]:[]),["F","F flip"],
          ...(run.free?[[run.free,run.free+" new tile in"]]:[]),...(fromHand&&run.choice.slot?[[run.choice.slot,run.choice.slot+" out"]]:[]),
          [t.cell,t.cell+" discard"],[run.moving||t.river_next,(run.moving||t.river_next||"")+" river"]].filter(([n])=>at(n))
        ctx.setLineDash([7,6]);path(stops.map(([n])=>lift(at(n),30)),colors.turn,2);ctx.setLineDash([])
        stops.forEach(([n,text],i)=>{const p=project(lift(at(n),30));dot(p,5,colors.turn);label(p,(i+1)+" "+text,colors.turn)})
      }
      const mv=run?.active&&run.need?.move
      if(mv&&at(mv.src)&&at(mv.dst)){
        const a=lift(at(mv.src),45),b=lift(at(mv.dst),45),pa=project(a),pb=project(b)
        path([a,b],colors.person,5)
        if(pa&&pb){
          const ang=Math.atan2(pb[1]-pa[1],pb[0]-pa[0]),h=14
          line([[pb[0]-h*Math.cos(ang-.45),pb[1]-h*Math.sin(ang-.45)],pb,[pb[0]-h*Math.cos(ang+.45),pb[1]-h*Math.sin(ang+.45)]],colors.person,5)
        }
        dot(pa,6,colors.person);label(pb,"You: "+mv.tile+" "+mv.src+" → "+mv.dst,colors.person)
      }
    }
    const plan=preview()
    if(enabled("plan")&&s.mode==="live"&&plan?.stamp_ns&&plan.survey===meta.manifest.files.pose.sha256
       &&plan.map_file===meta.manifest.files[plan.arm+"_map"]?.path&&meta.manifest.arms[plan.arm]){
      path(plan.path_mm,colors.plan,3)
      const p=project(plan.target_mm);dot(p,5,colors.plan)
      const delta=(s.stamp_ns-plan.stamp_ns)/1e9
      label(p,plan.arm+(Math.abs(delta)>1?" stale preview":" preview")+" · "+delta.toFixed(1)+" s offset",colors.plan)
    }
    if(enabled("turn")&&s.mode==="live")try{turnLayer(motionNow())}catch(e){console.warn("Arm path layer:",e)}   // never the whole view
    if(inspect.value==="Selection")details()
    const timing=(performance.now()-t).toFixed(1)
    el("Stats").textContent=(s.build_ms!=null?"Build "+s.build_ms+" ms　·　":"")+"Fetch "+lastRequest+" ms　·　Draw "+timing+" ms"
    el("Status").textContent=optical?(photo?"Source image with calibrated projections":"Camera projection only")+
      (meta.dual_feedback?" · Image matched arms only":""):
      "Drag to orbit　·　Shift and drag to pan　·　Scroll to zoom　·　Select a point to inspect"
  }
  canvas.onpointerdown=e=>{
    startDrag={x:e.clientX,y:e.clientY,yaw,pitch,dx,dy}
    canvas.setPointerCapture(e.pointerId)
  }
  canvas.onpointermove=e=>{
    if(!startDrag)return
    const x=e.clientX-startDrag.x,y=e.clientY-startDrag.y
    if(e.shiftKey||["rgb","depth","left","right"].includes(view.value)){
      dx=startDrag.dx+x;dy=startDrag.dy+y
    }else{
      yaw=startDrag.yaw+x*.009;pitch=Math.max(-1.57,Math.min(1.57,startDrag.pitch+y*.009))
    }
    redraw()
  }
  canvas.onpointercancel=()=>{startDrag=null}
  canvas.onpointerup=e=>{
    if(startDrag&&Math.hypot(e.clientX-startDrag.x,e.clientY-startDrag.y)<5){
      const rect=canvas.getBoundingClientRect()
      const distance=hit=>Math.hypot(e.clientX-rect.left-hit.p[0],e.clientY-rect.top-hit.p[1])
      const nearest=hits.sort((a,b)=>distance(a)-distance(b))[0]
      selected=nearest&&distance(nearest)<22?nearest.key:null
      inspect.value="Selection";redraw()
    }
    startDrag=null
  }
  canvas.onwheel=e=>{
    e.preventDefault()
    zoom=Math.min(8,Math.max(.35,zoom*Math.exp(-e.deltaY*.001)))
    redraw()
  }
  new ResizeObserver(redraw).observe(canvas)
  function warnings(){
    if(!state)return
    const notes=[...state.warnings]
    if(state.age_ms!=null){
      const age=state.age_ms+performance.now()-lastAgeAt
      notes.unshift((age>1000?"Stale view · ":"")+"RGB age "+Math.round(age)+" ms")
    }
    if(paused()&&!meta.replay)notes.unshift("Paused · Display frozen")
    el("Warning").textContent=notes.join("　·　")
  }
  async function refresh(){
    clearTimeout(timer)
    if(busy||!panel.open||!meta||document.hidden||paused()&&!meta.replay)return
    if(!dirty&&(meta.replay||source.value==="audit"))return
    busy=true
    const n=serial, key=route(), t=performance.now()
    try{
      const s=await get(key)
      if(s.version!==meta.version)throw Error("Calibration changed. Reload the page.")
      if(s.asset!==currentAsset){
        const pieces={}
        if(s.asset){
          const buffer=await get("cloud/"+s.asset,true)
          let offset=0
          for(const [name,count] of Object.entries(s.cloud)){
            pieces[name]=new Float32Array(buffer,offset,count*3)
            offset+=count*12
          }
          if(offset!==buffer.byteLength)throw Error("Incomplete cloud")
        }
        currentAsset=s.asset;cloud=pieces
      }
      if(n!==serial||route()!==key||paused()&&!meta.replay)return
      dirty=false;state=s;previous=key;lastAgeAt=performance.now()
      lastRequest=Math.round(lastAgeAt-t)
      details();warnings();redraw()
    }catch(e){
      state=null;redraw()
      el("Status").textContent="Unavailable · "+e.message
      el("Detail").textContent=el("Json").textContent=""
    }finally{
      busy=false
      if(n!==serial)timer=setTimeout(refresh,10)
      else if(!meta.replay&&source.value!=="audit")timer=setTimeout(refresh,220)
    }
  }
  async function init(){
    try{
      meta=await get("index")
      if(meta.dual_feedback&&!meta.replay)setInterval(pollEncoders,50)
      if(meta.discard_seats&&el("Rows")){
        const rows=new Map(Object.entries(meta.discard_seats).map(([k,seat])=>[seat,k.slice(0,2)]))
        for(const seat of [0,1,2,3,null]){
          const tag=document.createElement("span")
          tag.style.color=rowColor(seat)
          tag.textContent=ownerName(seat)+" · "+rows.get(seat)
          el("Rows").append(tag)
        }
      }
      if(meta.replay){
        source.add(new Option("Recorded observations","frame"))
        if(meta.archive.length){
          source.add(new Option("Saved fusion frames","archive"))
          if(!frame.value){
            source.value="archive"
            frame.value=firstFusion()
          }
        }
        meta.runs.forEach((r,i)=>source.add(new Option(r.name,"run/"+i)))
      }else{
        source.add(new Option("Live RGB and depth","live"))
        if(data.live_yolo)source.add(new Option("Latest fused observation","fusion"))
        if(meta.audit)source.add(new Option("Historical arm audit","audit"))
      }
      for(const [name,key] of [["Scene summary","Summary"],["Selected object","Selection"],["Left arm","left"],
        ["Right arm","right"],["Calibration and residuals","Calibration"],["Game and strategy","Game"],["Execution evidence","Execution"]]){
        inspect.add(new Option(name,key))
      }
      // A row review link requests the two preceding scans so the selected
      // frame can show stable occupancy. Never advance a live observation.
      const bookmark=/^#rows=([0-9]{1,25})$/.exec(window.location?.hash||"")
      if(meta.replay&&bookmark&&data.scanned?.includes(bookmark[1])){
        const i=data.scanned.indexOf(bookmark[1])
        busy=true
        try{
          source.value="frame";frame.value=bookmark[1];inspect.value="Game"
          for(const k of data.scanned.slice(Math.max(0,i-2),i))await get("frame/"+k)
        }finally{busy=false}
        panel.scrollIntoView({block:"start"})
      }
      timeline();request()
    }catch(e){el("Status").textContent="Unavailable · "+e.message}
  }
  panel.ontoggle=()=>{
    if(!panel.open)return
    if(!started){started=true;init()}
    else {dirty=true;refresh();redraw()}
  }
  window.tableTwin=(status,isPaused,plan,motion)=>{
    data=status;paused=isPaused;preview=plan;if(motion)motionNow=motion
    if(panel.hidden){panel.hidden=false;panel.open=data.mode==="replay"}
    if(!meta||!panel.open)return
    if(meta.replay&&!isRun()&&route()!==previous&&!busy){
      if(!meta.archive.includes(frame.value))source.value="frame"
      timeline();request()
    }
    if(!meta.replay&&!busy&&!paused()&&performance.now()-lastAgeAt>1000)refresh()
    warnings()
  }
})()
