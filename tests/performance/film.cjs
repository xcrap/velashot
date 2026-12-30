// End-to-end authoring, export and Vision replay. Needs macOS 14+, FFmpeg,
// Playwright and Chrome. No video input device is opened by this test.
const assert = require('node:assert/strict')
const {execFileSync,spawnSync} = require('node:child_process')
const fs = require('node:fs')
const path = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright')
const root = path.resolve(__dirname, '../..')
const source = process.argv[2] || (()=>{
  const base = path.join(root,'.build/test/commandsmocap')
  return path.join(base,fs.readdirSync(base).find(f=>/^made\.\d+$/.test(f)),'swing50')
})()
const out=fs.mkdtempSync(path.join(root,'.build/film-test.'))
const staged=path.join(out,'edited')
fs.mkdirSync(staged)
const cli=(...args)=>JSON.parse(execFileSync(path.join(root,'velashot'),['performance',...args],{encoding:'utf8'}))
const parse=file=>JSON.parse(fs.readFileSync(file,'utf8'))
function readGLB(file){
  const b=fs.readFileSync(file),n=b.readUInt32LE(12)
  const doc=JSON.parse(b.subarray(20,20+n))
  const anim=doc.animations[0]
  function buffer(i){
    const a=doc.accessors[i],view=doc.bufferViews[a.bufferView]
    const start=28+n+(view.byteOffset??0)+(a.byteOffset??0)
    return b.subarray(start,start+view.byteLength)
  }
  function track(name,property){
    const match=anim.channels.find(c=>doc.nodes[c.target.node].name===name&&c.target.path===property)
    return buffer(anim.samplers[match.sampler].output)
  }
  const attr=name=>buffer(doc.meshes[0].primitives[0].attributes[name])
  return {doc,anim,attr,track}
}
async function main(){
  const browser=await chromium.launch({channel:process.env.CHROME_CHANNEL||'chrome',args:['--enable-unsafe-swiftshader']})
  try{
    const page=await browser.newPage({viewport:{width:1280,height:840}})
    const errors=[]
    page.on('pageerror',err=>{errors.push(err.message);console.error(err.message)})
    page.on('request',r=>{if(!/^(file:|blob:|data:)/.test(r.url()))errors.push(r.url())})
    const open=async folder=>{
      await page.goto(pathToFileURL(path.resolve(folder,'index.html')).href)
      await page.waitForFunction(()=>document.querySelector('#source').textContent!=='')
    }
    const click=id=>page.locator('#'+id).click()
    const frame=async n=>{
      await page.fill('#scrub',String(n))
      await page.waitForFunction(n=>document.querySelector('#source').innerText===String(n),n)
    }
    const download=async id=>{
      const [file]=await Promise.all([page.waitForEvent('download',{timeout:5000}),click(id)])
      const dest=path.join(staged,file.suggestedFilename())
      await file.saveAs(dest)
      return dest
    }
    const upload=async(id,file)=>{
      const [dialog]=await Promise.all([page.waitForEvent('filechooser'),click(id)])
      await dialog.setFiles(file)
    }
    await open(source)
    await click('peak')
    // Render a one-second synthetic moving subject. This exercises the very
    // same Vision detector used for a camera without any camera access.
    for(let i=0;i<15;i++){
      await frame(Math.round(49*i/14))
      const png=await page.evaluate(()=>{
        renderer.render(scene,camera)
        return canvas.toDataURL('image/png').split(',')[1]
      })
      fs.writeFileSync(path.join(out,'frame'+i+'.png'),Buffer.from(png,'base64'))
    }
    const movie=path.join(out,'pose.mp4')
    execFileSync('ffmpeg',['-v','error','-framerate','15','-i',path.join(out,'frame%d.png'),
      '-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-c:v','libx264',movie])

    await frame(24)
    await page.selectOption('#character',{label:'Atlas'})
    await page.fill('#head','1.12')
    await page.fill('#actorName','Orion')
    await click('storeActor')
    const actor=await download('shareActor')
    assert.equal(parse(actor).head,1.12)
    await page.selectOption('#character',{label:'Kite'})
    await upload('loadActor',actor)
    await page.waitForFunction(()=>document.querySelector('#actorName').value==='Orion')
    await page.locator('#cast summary').click()
    await page.locator('#lighting summary').click()
    await page.selectOption('#shot','auto')
    await page.fill('#power','4.1')
    await page.fill('#azimuth','-18')
    await page.locator('#motion summary').click()
    await page.selectOption('#joint','LeftArm')
    await page.fill('#roll','35')
    await page.waitForFunction(()=>document.querySelector('#keyframe').textContent==='◆ 24')
    await click('deleteKey')
    await click('undoKey')
    await page.waitForFunction(()=>document.querySelector('#roll').value==='35')
    const edit=await download('saveEdit')
    assert.deepEqual(parse(edit).keys,[{i:24,joint:'LeftArm',v:[0,0,35]}])
    assert.equal(parse(edit).look.shot,'auto')
    await page.screenshot({path:path.join(out,'editor.png')})
    await open(source)
    await page.waitForFunction(()=>document.querySelector('#character').options.length===5)
    await upload('loadEdit',edit)
    await page.waitForFunction(()=>document.querySelector('#edits').innerText==='Edit loaded.')
    await frame(24)
    const glb=await download('save')
    const motion=await download('saveMotion')
    const src=readGLB(path.join(source,'capture.glb')),baked=readGLB(glb)
    assert.equal(baked.doc.cameras.length,1)
    assert.equal(baked.doc.extensions.KHR_lights_punctual.lights[0].intensity,4.1)
    assert.deepEqual(baked.anim.extras.velashot,parse(edit))
    assert.notDeepEqual(baked.attr('COLOR_0'),src.attr('COLOR_0'))
    assert.notDeepEqual(baked.attr('POSITION'),src.attr('POSITION'))
    const arm=baked.track('LeftArm','rotation'),old=src.track('LeftArm','rotation')
    assert.notDeepEqual(arm.subarray(24*16,25*16),old.subarray(24*16,25*16))
    assert.deepEqual(baked.track('RightArm','rotation'),src.track('RightArm','rotation'))
    const cam=baked.track('Shot','translation')
    assert.notDeepEqual(cam.subarray(0,12),cam.subarray(-12))
    assert.equal(fs.readFileSync(motion,'utf8').trim().split('\n').length,51)
    assert(cli('verify',staged).ok)
    const replay=path.join(out,'vision')
    const run=cli('live','--movie',movie,'--fps','15','--seconds','1','-o',replay)
    assert(run.ok)
    const {frames,metadata}=parse(path.join(replay,'observations.json'))
    assert.equal(metadata.tracker,'apple-vision-3d')
    const valid=frames.filter(Boolean)
    assert(valid.length>=10)
    const y=valid.map(p=>p[15][1])
    assert(Math.max(...y)-Math.min(...y)>10,'wrist should move in the movie')
    assert(cli('verify',replay).ok)
    await open(replay)
    await page.waitForFunction(()=>document.querySelector('#source').innerText==='3'||+document.querySelector('#source').innerText>3)
    await page.screenshot({path:path.join(out,'replay.png')})
    const empty=path.join(out,'empty.mov'),unused=path.join(out,'unused')
    execFileSync('ffmpeg',['-v','error','-f','lavfi','-i','color=c=black:s=320x240:r=15:d=1',
      '-pix_fmt','yuv420p','-c:v','libx264',empty])
    const failure=spawnSync(path.join(root,'velashot'),['performance','live','--movie',empty,'-o',unused],{encoding:'utf8'})
    assert.equal(failure.status,1)
    assert.match(failure.stderr,/No complete pose recorded/)
    assert(!fs.existsSync(unused))
    assert.deepEqual(errors,[])
    console.log(`Character library, shot, motion edits, GLB and .motion verification passed. Vision replay tracked ${valid.length}/${frames.length} frames. ${out}`)
  }finally{await browser.close()}
}
main().catch(error=>{console.error(error);console.error(out);process.exitCode=1})
