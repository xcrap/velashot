// Take editor. The original GLB stays intact. Pose changes are always applied
// to the original animation curves and bind mesh, so an undo does not drift.
const editor = (() => {
  const rigs = [
    {name:'Kite',shell:'#ecece4',accent:'#ff822d',visor:'#87f5fb',head:1,chest:1,armor:1},
    {name:'Scout',shell:'#d8efd1',accent:'#189788',visor:'#e6ff63',head:1.26,chest:.89,armor:.78},
    {name:'Atlas',shell:'#6575a0',accent:'#ffcc5d',visor:'#b6f8ff',head:.92,chest:1.21,armor:1.4},
    {name:'Sable',shell:'#483f50',accent:'#de557d',visor:'#8efdc9',head:1.12,chest:1.12,armor:1.2}
  ]
  const defaults = {power:2.55,rimPower:3.2,fill:1.55,azimuth:37,keyColor:'#ffefd6',rimColor:'#c5dbff',backdrop:'#272e37',shot:'manual'}
  const dimensions = [
    ['head','Head size',.75,1.35,.01],['chest','Torso width',.8,1.3,.01],['armor','Arm armor',.7,1.5,.01]
  ]
  const lamps = [
    ['power','Key intensity',0,8,.05],['azimuth','Key angle',-180,180,1],
    ['rimPower','Rim intensity',0,8,.05],['fill','Sky fill',0,4,.05]
  ]
  const angles = [['pitch','Pitch',-90,90,1],['yaw','Yaw',-90,90,1],['roll','Roll',-90,90,1]]
  const joints = ['Head','Chest','Spine','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand']
  const history = new WeakMap()
  const actorColors = ['shell','accent','visor']
  const lightColors = ['keyColor','rimColor','backdrop']
  const reports = msg => $('edits').textContent=msg
  const fps = () => current.data.summary.fps
  const count = () => current.data.contacts.length
  const now = () => Math.min(count()-1, Math.round(time*fps()))
  const radians = n => n * Math.PI/180
  const copy = o => JSON.parse(JSON.stringify(o))
  const storage = 'velashot.characters.v1'
  const joint = () => $('joint').value
  let actor = {...rigs[0]}, look = {...defaults}, state, mesh, original, importer, drag
  const keyAt = i => state.keys.find(k=>k.joint===joint()&&k.i===i)
  const moveTo = i => {
    play(false)
    time = Math.min(i/fps(),current.duration)
    lastFrame = -1
  }
  function controls(parent,rows,callback){
    for(const [key,title,min,max,step] of rows){
      const field=document.createElement('div')
      field.className='field'
      field.innerHTML=`<div class="row"><label for="${key}">${title}</label><output id="${key}Label"></output></div><input id="${key}" type="range">`
      $(parent).append(field)
      Object.assign($(key),{min,max,step})
      $(key).oninput=()=>{
        adjust(key,+$(key).value)
        callback(key,+$(key).value)
      }
    }
  }
  function adjust(key,value){
    const el=$(key)
    el.value=value
    el.style.setProperty('--pct',100*(value-el.min)/(el.max-el.min)+'%')
    $(key+'Label').textContent=el.value
  }
  // Characters share the film rig. Reshape armor in bind space around the
  // right pivot for each joint. Leave grip, box and contact surfaces alone.
  function dress(){
    const a=mesh.geometry.attributes
    const paint=actorColors.map(k=>new T.Color(actor[k]))
    const originalShape=actor.head===1&&actor.chest===1&&actor.armor===1
    const defaultColors=actorColors.every(k=>actor[k]===rigs[0][k])
    for(const name of ['position','normal','color'])a[name].array.set(original[name])
    for(let i=0;i<a.position.count;i++){
      const bone=a.skinIndex.getX(i)
      const name=mesh.skeleton.bones[bone].name
      if(name==='Box')continue
      if(!defaultColors){
        const r=a.color.getX(i),g=a.color.getY(i),b=a.color.getZ(i)
        let tint, shade=1
        if(r>.8&&g>.7)tint=paint[0]
        else if(r>.7&&g<.3){tint=paint[1];shade=r}
        else if(b>.9&&r<.3)tint=paint[2]
        if(tint)a.color.setXYZ(i,tint.r*shade,tint.g*shade,tint.b*shade)
      }
      if(originalShape)continue
      const center=mesh.skeleton.boneInverses[bone].elements
      let x=1,y=1,z=1
      if(name==='Head')x=y=z=actor.head
      else if(name==='Chest'||name==='Spine'){x=actor.chest;z=Math.sqrt(x)}
      else if(name.endsWith('Arm'))y=z=actor.armor
      else continue
      a.position.setXYZ(i,(a.position.getX(i)+center[12])*x-center[12],
        (a.position.getY(i)+center[13])*y-center[13],(a.position.getZ(i)+center[14])*z-center[14])
      const n=new T.Vector3(a.normal.getX(i)/x,a.normal.getY(i)/y,a.normal.getZ(i)/z).normalize()
      a.normal.setXYZ(i,n.x,n.y,n.z)
    }
    for(const name of ['position','normal','color'])a[name].needsUpdate=true
    mesh.geometry.computeBoundingSphere()
  }
  const validNumber=(v,lo,hi)=>Number.isFinite(v)&&v>=lo&&v<=hi
  function settings(value,sliders,colors){
    const checked={}
    for(const [k,,lo,hi] of sliders){
      if(!validNumber(value[k],lo,hi))throw Error('Value outside range for '+k)
      checked[k]=value[k]
    }
    for(const k of colors){
      if(typeof value[k]!=='string'||!/^#[0-9a-f]{6}$/i.test(value[k]))throw Error('Invalid color for '+k)
      checked[k]=value[k]
    }
    return checked
  }
  function character(value){
    const name=value.name
    if(typeof name!=='string'||!name.trim()||name.length>32)throw Error('Enter a character name of 1–32 letters.')
    return {name:name.trim(),...settings(value,dimensions,actorColors)}
  }
  function loadActor(value){
    actor=character(value)
    $('actorName').value=actor.name
    for(const [key] of dimensions)adjust(key,actor[key])
    for(const key of actorColors)$(key).value=actor[key]
    $('character').replaceChildren(...rigs.map((rig,i)=>new Option(rig.name,String(i))))
    $('character').selectedIndex=rigs.findIndex(r=>r.name===actor.name)
    dress()
  }
  function remember(){
    const value=character({...actor,name:$('actorName').value})
    const at=rigs.findIndex(r=>r.name===value.name)
    if(at>=0&&at<4)throw Error('Choose a new name to save a built-in character.')
    if(at<0)rigs.push(value)
    else rigs[at]=value
    loadActor(value)
    try{
      localStorage.setItem(storage,JSON.stringify(rigs.slice(4)))
      reports('Saved in this browser. Download the character to reuse it on another page.')
    }catch{reports('Saved for this session. Download the character to keep it.')}
  }
  try{
    for(const value of JSON.parse(localStorage.getItem(storage)||'[]').slice(0,200))rigs.push(character(value))
  }catch{/* An offline file may have no browser storage. File import still works. */}
  controls('shape',dimensions,(k,v)=>{actor[k]=v;dress()})
  for(const key of actorColors)$(key).oninput=()=>{actor[key]=$(key).value;dress()}
  $('character').onchange=()=>loadActor(rigs[+$('character').value])
  $('storeActor').onclick=()=>{try{remember()}catch(e){reports(e.message)}}
  $('shareActor').onclick=()=>{
    try{
      const data=character({...actor,name:$('actorName').value})
      download(JSON.stringify(data,null,2),'character.json','application/json')
    }catch(e){reports(e.message)}
  }

  function lighting(){
    light.intensity=look.power
    light.color.set(look.keyColor)
    light.position.set(5*Math.sin(radians(look.azimuth)),6,5*Math.cos(radians(look.azimuth)))
    rim.intensity=look.rimPower
    rim.color.set(look.rimColor)
    sky.intensity=look.fill
    scene.background.set(look.backdrop)
    scene.fog.color.set(look.backdrop)
  }
  function setShot(name){
    const was=orbit.enabled
    look.shot=$('shot').value=name
    orbit.enabled=name==='manual'
    $('follow').disabled=!orbit.enabled
    $('director').ariaPressed=String(!orbit.enabled)
    canvas.classList.toggle('directed',!orbit.enabled)
    if(!was&&orbit.enabled)resetView()
  }
  function manual(){setShot('manual');resetView()}
  controls('lamps',lamps,(k,v)=>{look[k]=v;lighting()})
  for(const key of lightColors)$(key).oninput=()=>{look[key]=$(key).value;lighting()}
  $('shot').onchange=()=>setShot($('shot').value)
  $('director').onclick=()=>setShot(orbit.enabled?'auto':'manual')

  // Move around the root and ease the aim down to the torso during a reach.
  // The same deterministic function drives export and interactive scrubbing.
  function poseCamera(cam,t){
    const d=current.data,s=d.spec.scale
    const u=t/current.duration
    const root=current.root.getWorldPosition(new T.Vector3())
    const chest=current.model.getObjectByName('Chest').getWorldPosition(new T.Vector3())
    let yaw=-.84,range=4.8,target=root.clone().add(new T.Vector3(0,.9*s,0))
    if(look.shot==='portrait'){
      target=chest
      yaw=-.45
      range=2.35
    }else if(look.shot==='auto'){
      const slow=(1-Math.cos(Math.PI*u))/2
      yaw=-.93+1.55*slow
      const weight=direct ? .19 : .25+.16*Math.sin(Math.PI*u)
      target.lerp(chest,weight)
      if(!direct)target.lerp(current.model.getObjectByName('Box').getWorldPosition(new T.Vector3()),.19)
      range=4.45-.33*Math.sin(Math.PI*u)
    }
    const axis=new T.Vector3(Math.sin(yaw),.18,Math.cos(yaw)).normalize()
    let distance=Math.max(range,3.8/cam.aspect)*s
    // Keep an outstretched hand, raised arm or unusual body proportions in
    // shot. Measure against the camera's frustum, including each joint's depth.
    if(look.shot!=='portrait'){
      const lateral=new T.Vector3().crossVectors(cam.up,axis).normalize()
      const vertical=new T.Vector3().crossVectors(axis,lateral)
      const tan=.93*Math.tan(radians(cam.fov/2))
      const delta=new T.Vector3()
      for(const node of mesh.skeleton.bones){
        node.getWorldPosition(delta).sub(target)
        const margin=node.name==='Head' ? .21*actor.head*s :
          node.name==='Box' ? Math.max(...d.spec.box_size)*.65 : .16*s
        distance=Math.max(distance,delta.dot(axis)+Math.max(
          (Math.abs(delta.dot(lateral))+margin)/cam.aspect,Math.abs(delta.dot(vertical))+margin)/tan)
      }
    }
    cam.position.copy(axis).multiplyScalar(distance).add(target)
    cam.lookAt(target)
  }
  function directCamera(){poseCamera(camera,time)}

  // Unkeyed ends are neutral. Smooth interpolation takes the shortest arc
  // between two local rotations. Editing one joint preserves every other track.
  function turn(values){
    const q=new T.Quaternion()
    for(const [i,v] of values.entries())q.multiply(new T.Quaternion().setFromAxisAngle(
      new T.Vector3(Number(i===0),Number(i===1),Number(i===2)),radians(v)))
    return q
  }
  function applyKeys(){
    for(const [name,{track,source}] of original.rotations){
      const keyed=state.keys.filter(k=>k.joint===name).sort((a,b)=>a.i-b.i)
      track.values.set(source)
      if(!keyed.length)continue
      if(keyed[0].i!==0)keyed.unshift({i:0,v:[0,0,0]})
      if(keyed.at(-1).i<count()-1)keyed.push({i:count()-1,v:[0,0,0]})
      for(let k=1;k<keyed.length;k++){
        const a=keyed[k-1],b=keyed[k],qa=turn(a.v),qb=turn(b.v)
        for(let i=a.i;i<=b.i;i++){
          const u=(i-a.i)/(b.i-a.i)
          const delta=qa.clone().slerp(qb,u*u*(3-2*u))
          new T.Quaternion().fromArray(source,4*i).multiply(delta).normalize().toArray(track.values,4*i)
        }
      }
    }
    const sorted=state.keys.slice().sort((a,b)=>a.i-b.i)
    $('keys').replaceChildren(new Option(sorted.length?'Go to keyframe':'No keyframes',''),
      ...sorted.map(k=>new Option(`Frame ${k.i} · ${k.joint}`,state.keys.indexOf(k))))
    $('keys').disabled=!sorted.length
    $('undoKey').disabled=!state.undo.length
    lastFrame=-1
  }
  function frame(i){
    const key=keyAt(i)
    adjustScrub(i)
    $('keyframe').textContent=(key?'◆ ':'')+i
    $('deleteKey').disabled=!key
    for(const [axis,[name]] of angles.entries())adjust(name,key?.v[axis]??0)
  }
  function storeKey(remove=false){
    const i=now()
    const values=angles.map(([name])=>+$(name).value)
    moveTo(i)
    if(!drag)pushUndo()
    state.keys=state.keys.filter(k=>k.i!==i||k.joint!==joint())
    if(!remove)state.keys.push({i,joint:joint(),v:values})
    applyKeys()
    reports(state.keys.length?'Pose edited. Analysis and contact intervals describe the source motion.':'')
  }
  function pushUndo(){
    state.undo.push(copy(state.keys))
    if(state.undo.length>30)state.undo.shift()
  }
  function adjustScrub(i){
    $('scrub').value=String(i)
    $('scrub').style.setProperty('--pct',100*i/Math.max(1,count()-1)+'%')
    $('frameNo').textContent=i+' / '+(count()-1)
  }
  $('scrub').oninput=()=>moveTo(+$('scrub').value)
  $('joint').replaceChildren(...joints.map(j=>new Option(j.replace(/(Left|Right)/,'$1 '),j)))
  $('joint').onchange=()=>frame(now())
  controls('angles',angles,()=>{storeKey();drag=true})
  for(const [key] of angles){
    $(key).onchange=$(key).onblur=()=>{drag=false}
    $(key).onpointerdown=()=>{play(false);drag=false}
  }
  $('setKey').onclick=()=>storeKey()
  $('deleteKey').onclick=()=>storeKey(true)
  $('undoKey').onclick=()=>{if(state.undo.length){state.keys=state.undo.pop();applyKeys()}}
  $('keys').onchange=()=>{
    if($('keys').value==='')return
    const key=state.keys[+$('keys').value]
    $('joint').value=key.joint
    moveTo(key.i)
    $('keys').selectedIndex=0
  }
  function markers(ctx,x){
    ctx.fillStyle='#7adcc6'
    for(const key of state.keys){
      const p=x(key.i)
      ctx.beginPath();ctx.moveTo(p,1);ctx.lineTo(p+7,9);ctx.lineTo(p,17);ctx.lineTo(p-7,9);ctx.fill()
    }
  }
  function select(item){
    if(!history.has(item.data))history.set(item.data,{keys:[],undo:[]})
    state=history.get(item.data)
    item.model.traverse(o=>{if(o.isSkinnedMesh)mesh=o})
    original={rotations:new Map()}
    for(const name of ['position','color','normal'])original[name]=mesh.geometry.attributes[name].array.slice()
    for(const track of item.animation.tracks){
      const [bone,kind]=track.name.split('.')
      if(kind==='quaternion'&&joints.includes(bone))original.rotations.set(bone,{track,source:track.values.slice()})
    }
    $('scrub').max=count()-1
    if(direct)$('cast').open=true
    loadActor(actor)
    for(const [k] of lamps)adjust(k,look[k])
    for(const k of lightColors)$(k).value=look[k]
    setShot(look.shot)
    lighting()
    applyKeys()
    reports('')
  }

  function project(){
    return {version:1,take:current.data.spec.name,frames:count(),fps:fps(),keys:state.keys,actor,look}
  }
  $('saveEdit').onclick=()=>download(JSON.stringify(project(),null,2),current.data.spec.name+'.edit.json','application/json')
  function openFile(kind){
    importer=kind
    $('importData').value=''
    $('importData').click()
  }
  $('loadEdit').onclick=()=>openFile('edit')
  $('loadActor').onclick=()=>openFile('actor')
  $('importData').onchange=async()=>{
    const file=$('importData').files[0]
    if(!file)return
    try{
      if(file.size>2e6)throw Error('Choose a smaller JSON file.')
      const data=JSON.parse(await file.text())
      if(importer==='actor'){
        loadActor(data)
        reports('Character loaded. Give it a name to save it to the library.')
        return
      }
      if(data.version!==1||data.take!==current.data.spec.name||data.frames!==count()||data.fps!==fps())
        throw Error('Open the matching take before loading these edits.')
      const profile=character(data.actor),lights=settings(data.look,lamps,lightColors)
      if(!['auto','wide','manual','portrait'].includes(data.look.shot))throw Error('Unknown camera.')
      lights.shot=data.look.shot
      const seen=new Set()
      const keys=data.keys.map(({joint,i,v})=>{
        const id=joint+'/'+i
        if(!joints.includes(joint)||!Number.isInteger(i)||i<0||i>=count()||seen.has(id)||
           !Array.isArray(v)||v.length!==3||!v.every(x=>Number.isInteger(x)&&Math.abs(x)<=90))
          throw Error('Invalid pose keyframe.')
        seen.add(id)
        return {joint,i,v}
      })
      pushUndo()
      state.keys=keys
      look=lights
      loadActor(profile)
      for(const [k] of lamps)adjust(k,look[k])
      for(const k of lightColors)$(k).value=look[k]
      lighting()
      setShot(look.shot)
      applyKeys()
      reports('Edit loaded.')
    }catch(error){reports(error.message)}
  }

  // Sample the identical animated skeleton used in the preview. Restore the
  // cursor afterwards, including when a download is cancelled or fails.
  function sampleFrames(consume){
    function seek(t){
      current.action.paused=false
      current.mixer.setTime(t)
      current.model.updateMatrixWorld(true)
    }
    try{
      for(let i=0;i<count();i++){
        const t=i/fps()
        seek(t)
        consume(i,t)
      }
    }finally{seek(time)}
  }
  $('saveMotion').onclick=()=>{
    const list=['Hips','Spine','Chest','Head','LeftArm','LeftForeArm','LeftHand',
      'RightArm','RightForeArm','RightHand','LeftUpLeg','LeftLeg','LeftFoot','LeftToeBase',
      'RightUpLeg','RightLeg','RightFoot','RightToeBase','Root','LeftClavicle','RightClavicle','Box']
    const nodes=list.map(name=>current.model.getObjectByName(name))
    const rows=[`motion1 ${count()} ${fps()} ${list.length}`]
    sampleFrames(i=>{
      // Direct motion files do not refer to an object held in the hands.
      const values=nodes.flatMap(node=>node?node.getWorldPosition(new T.Vector3()).toArray():[0,0,0])
      const mask=direct ? current.data.soles[i] : current.data.contacts[i]
      rows.push([mask,...values.map(n=>n.toFixed(7))].join(' '))
    })
    download(rows.join('\n')+'\n',current.data.spec.name+'.motion','text/plain')
  }

  // Velashot GLBs have one skin, tightly packed attribute and rotation
  // accessors, one time base and one animation. Preserve their original
  // inverse binds, extras, contact intervals, translation curves and indices.
  function editedGLB(){
    if(!state.keys.length&&Object.keys(defaults).every(k=>look[k]===defaults[k])&&
       Object.keys(rigs[0]).every(k=>actor[k]===rigs[0][k]))return current.bytes
    const input=current.bytes
    const header=new DataView(input.buffer,input.byteOffset)
    const length=header.getUint32(12,true)
    const doc=JSON.parse(new TextDecoder().decode(input.subarray(20,20+length)))
    const bin=input.slice(length+28)
    const parts=[bin]
    const anim=doc.animations[0], attr=doc.meshes[0].primitives[0].attributes
    const nodes=doc.scenes[doc.scene].nodes
    function update(id,values,width){
      const a=doc.accessors[id], b=doc.bufferViews[a.bufferView]
      if(a.count*width!==values.length||a.componentType!==5126||b.byteStride)throw Error('Unsupported GLB layout')
      new Float32Array(bin.buffer,(b.byteOffset??0)+(a.byteOffset??0),values.length).set(values)
      if(a.min||a.max){
        a.min=Array(width).fill(Infinity)
        a.max=Array(width).fill(-Infinity)
        for(let i=0;i<values.length;i++){
          a.min[i%width]=Math.min(a.min[i%width],values[i])
          a.max[i%width]=Math.max(a.max[i%width],values[i])
        }
      }
    }
    for(const [name,id] of [['position',attr.POSITION],['normal',attr.NORMAL],['color',attr.COLOR_0]]){
      const data=mesh.geometry.attributes[name]
      update(id,data.array,data.itemSize)
    }
    for(const {target,sampler} of anim.channels){
      if(target.path!=='rotation')continue
      const changed=original.rotations.get(doc.nodes[target.node].name)
      if(changed)update(anim.samplers[sampler].output,changed.track.values,4)
    }
    anim.extras.velashot=project()
    // Directional lights face down local -Z in KHR_lights_punctual.
    const extension='KHR_lights_punctual'
    doc.extensionsUsed=[...new Set([...(doc.extensionsUsed??[]),extension])]
    doc.extensions={...doc.extensions,[extension]:{lights:[]}}
    for(const [i,lamp] of [light,rim].entries()){
      const aim=new T.PerspectiveCamera()
      aim.position.copy(lamp.position)
      aim.lookAt(0,0,0)
      const name=i?'Rim':'Key'
      doc.extensions[extension].lights.push({name,type:'directional',color:lamp.color.toArray(),intensity:lamp.intensity})
      nodes.push(doc.nodes.length)
      doc.nodes.push({name,rotation:aim.quaternion.toArray(),extensions:{[extension]:{light:i}}})
    }
    doc.cameras=[{name:'Shot',type:'perspective',perspective:{
      aspectRatio:camera.aspect,yfov:radians(camera.fov),znear:camera.near,zfar:camera.far
    }}]
    const cameraNode=doc.nodes.length
    nodes.push(cameraNode)
    doc.nodes.push({name:'Shot',camera:0})
    if(look.shot==='manual'){
      doc.nodes[cameraNode].translation=camera.position.toArray()
      doc.nodes[cameraNode].rotation=camera.quaternion.toArray()
    }else{
      const positions=new Float32Array(count()*3),rotations=new Float32Array(count()*4)
      const cam=camera.clone(),last=new T.Quaternion()
      sampleFrames((i,t)=>{
        poseCamera(cam,t)
        if(i&&last.dot(cam.quaternion)<0){
          const q=cam.quaternion
          q.set(-q.x,-q.y,-q.z,-q.w)
        }
        last.copy(cam.quaternion)
        cam.position.toArray(positions,i*3)
        cam.quaternion.toArray(rotations,i*4)
      })
      for(const [path,type,keys] of [['translation','VEC3',positions],['rotation','VEC4',rotations]]){
        const bufferView=doc.bufferViews.length
        doc.bufferViews.push({buffer:0,byteLength:keys.byteLength,byteOffset:parts.reduce((n,x)=>n+x.byteLength,0)})
        parts.push(new Uint8Array(keys.buffer))
        const output=doc.accessors.length
        doc.accessors.push({bufferView,componentType:5126,count:count(),type})
        anim.channels.push({target:{node:cameraNode,path},sampler:anim.samplers.length})
        anim.samplers.push({input:anim.samplers[0].input,output,interpolation:'LINEAR'})
      }
    }
    const size=doc.buffers[0].byteLength=parts.reduce((n,x)=>n+x.byteLength,0)
    const text=new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(text.length/4)*4
    const result=new Uint8Array(28+padded+size),view=new DataView(result.buffer)
    for(const [i,v] of [0x46546c67,2,result.length,padded,0x4e4f534a].entries())view.setUint32(4*i,v,true)
    result.fill(32,20,20+padded)
    result.set(text,20)
    view.setUint32(20+padded,size,true)
    view.setUint32(24+padded,0x004e4942,true)
    let offset=28+padded
    for(const part of parts){result.set(part,offset);offset+=part.length}
    return result
  }
  function exportGLB(){
    try{
      const data=editedGLB()
      download(data,current.data.spec.name+'.glb','model/gltf-binary')
      if(data!==current.bytes)reports('Edited GLB ready. Save Motion beside it to keep matching joint positions.')
    }catch(error){reports(error.message)}
  }
  return {select,frame,manual,markers,direct:directCamera,exportGLB}
})()
